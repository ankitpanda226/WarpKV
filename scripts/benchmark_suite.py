#!/usr/bin/env python3
"""Repeated Split-KV measurements; run only in an allocated COOK GPU job."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import random
import statistics
import subprocess

SHAPES=((1,1,1),(1,17,7),(1,129,32),(1,513,64),
        (1,2048,128),(1,8192,256),(8,17,33),(8,129,64),
        (8,513,64),(8,2048,128),(8,8192,64),(32,17,256),
        (32,129,64),(32,513,128),(32,2048,64),(32,8192,128))
# Frozen before evaluating tokens-v1. No exact workload overlaps with SHAPES.
HELDOUT_SHAPES=((2,1,17),(1,2,16),(4,7,31),(8,15,64),
                (2,16,33),(4,18,128),(16,31,64),(8,32,129),
                (4,33,64),(16,63,128),(2,64,256),(8,65,96),
                (16,127,64),(4,255,128),(16,1024,32),(2,4097,128))
# Tuples are (query_heads,tokens,dim,kv_heads); include MHA controls.
GQA_SHAPES=((1,1,1,1),(8,17,33,8),(8,17,33,2),(8,17,33,1),
            (8,129,64,8),(8,129,64,2),(16,513,128,4),(32,2048,64,8),
            (32,129,64,1),(8,8192,256,1),(16,1,256,1),(4,65,7,2))
SPLITS=(1,2,4,8)
HEADER=('kernel','heads','kv_heads','tokens','dim','splits','ms','max_abs_error','scratch_bytes','kv_cache_bytes')
FIELDS=('trial','seed','iterations','order')+HEADER

def now():
    return datetime.now(timezone.utc).isoformat()

def save_json(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def parse_output(text,shape,kv_heads=None):
    kv_heads=shape[0] if kv_heads is None else kv_heads
    if not 1<=kv_heads<=shape[0] or shape[0]%kv_heads:raise ValueError('invalid query/KV ratio')
    reader=csv.DictReader(io.StringIO(text))
    if tuple(reader.fieldnames or ())!=HEADER:raise ValueError('unexpected Split-KV header')
    rows=list(reader)
    if len(rows)!=4:raise ValueError('expected four split variants')
    for row in rows:
        for key in ('heads','kv_heads','tokens','dim','splits','scratch_bytes','kv_cache_bytes'):row[key]=int(row[key])
        if tuple(row[k] for k in ('heads','tokens','dim'))!=tuple(shape):raise ValueError('shape mismatch')
        if row['kv_heads']!=kv_heads:raise ValueError('KV head count mismatch')
        if row['kv_cache_bytes']!=kv_heads*((shape[1]+15)//16)*16*shape[2]*8:raise ValueError('KV cache size mismatch')
        if row['kernel']!='paged_decode' or row['splits'] not in SPLITS:raise ValueError('unknown variant')
        if row['scratch_bytes']!=shape[0]*row['splits']*(shape[2]+2)*4:raise ValueError('scratch size mismatch')
        for key in ('ms','max_abs_error'):
            row[key]=float(row[key])
            if not math.isfinite(row[key]) or row[key]<0:raise ValueError('invalid numeric result')
        if row['ms']<=0:raise ValueError('nonpositive timing')
    if sorted(r['splits'] for r in rows)!=list(SPLITS):raise ValueError('duplicate/missing split variant')
    return rows

def quantile(values,q):
    values=sorted(values);position=(len(values)-1)*q;lo=int(position);hi=math.ceil(position)
    return values[lo]+(values[hi]-values[lo])*(position-lo)

def summarize(rows):
    groups={}
    for row in rows:
        key=tuple(int(row[k]) for k in ('heads','kv_heads','tokens','dim','splits'))
        groups.setdefault(key,[]).append(row)
    summary=[]
    for (h,kv,t,d,s),samples in sorted(groups.items()):
        times=[float(r['ms']) for r in samples]
        summary.append(dict(heads=h,kv_heads=kv,tokens=t,dim=d,splits=s,trials=len(samples),
            kv_cache_bytes=kv*((t+15)//16)*16*d*8,mha_cache_bytes=h*((t+15)//16)*16*d*8,kv_storage_reduction=h/kv,
            median_ms=statistics.median(times),min_ms=min(times),p25_ms=quantile(times,.25),
            p75_ms=quantile(times,.75),max_ms=max(times),
            max_abs_error=max(float(r['max_abs_error']) for r in samples),
            scratch_bytes=h*s*(d+2)*4))
    for row in summary:
        group=[r for r in summary if (r['heads'],r['kv_heads'],r['tokens'],r['dim'])==(row['heads'],row['kv_heads'],row['tokens'],row['dim'])]
        base=next(r for r in group if r['splits']==1)
        row['speedup_over_split1']=base['median_ms']/row['median_ms']
        row['best_measured_splits']=min(group,key=lambda r:r['median_ms'])['splits']
    return summary

def run_suite(executable,destination,trials=4,iterations=20,shapes=SHAPES,timeout=180):
    if trials not in range(4,101,4):raise ValueError('trials must be a multiple of four in [4,100]')
    if not 1<=iterations<=10000:raise ValueError('invalid iterations')
    if not shapes or any(len(s) not in (3,4) or any(not 1<=x<=limit for x,limit in zip(s[:3],(32,8192,256))) for s in shapes):raise ValueError('invalid shapes')
    normalized=[tuple(s[:3])+(s[3] if len(s)==4 else s[0],) for s in shapes]
    if len(set(normalized))!=len(normalized) or any(not 1<=kv<=h or h%kv for h,t,d,kv in normalized):raise ValueError('invalid or duplicate query/KV workload')
    executable=Path(executable).resolve()
    if not executable.is_file():raise FileNotFoundError(executable)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    raw=destination/'raw';raw.mkdir()
    tasks=[dict(shape=list(shape[:3]),kv_heads=shape[3],trial=trial,seed=3000+trial,order=(trial-1)%4+1) for shape in normalized for trial in range(1,trials+1)]
    random.Random(20261129).shuffle(tasks)
    manifest=dict(schema_version=2,status='running',start_utc=now(),completed_trials=0,tasks=tasks,
        shape_profile='gqa-v1' if tuple(shapes)==GQA_SHAPES else 'heldout-v1' if tuple(shapes)==HELDOUT_SHAPES else 'training-or-custom',
        kv_layout='FP32 K+V bytes include page padding, exclude query/page table/scratch; contiguous groups map query_head // (query_heads/kv_heads)',
        frozen_policy='tokens-v1: split1 if tokens==1; split4 if 2<=tokens<=32; split8 otherwise',
        splits=SPLITS,iterations=iterations,shuffle_seed=20261129,
        executable=str(executable),executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        reference='CPU double dot-product, dense stable softmax and weighted sum',
        validation_atol=2e-5,validation_rtol=2e-3,
        timing='CUDA events across decode plus merge; three warmups; allocation, input generation, transfer and CPU reference excluded',
        scope='FP32 single-query paged decode, page size 16, reversed physical page map; all-split comparison, no vendor baseline or auto-mode timing distribution')
    save_json(destination/'manifest.json',manifest);samples=[]
    try:
        with (destination/'trials.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
            for index,task in enumerate(tasks,1):
                command=[str(executable),*map(str,task['shape']),'--seed',str(task['seed']),
                         '--iterations',str(iterations),'--order',str(task['order']),'--kv-heads',str(task['kv_heads'])]
                label='%03d_%s_trial%d'%(index,'x'.join(map(str,task['shape'])),task['trial'])
                try:result=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    for suffix,value in (('stdout.csv',error.stdout),('stderr.log',error.stderr)):
                        if isinstance(value,bytes):value=value.decode(errors='replace')
                        (raw/(label+'.'+suffix)).write_text(value or '')
                    save_json(raw/(label+'.json'),dict(command=command,status='timeout'))
                    raise RuntimeError('trial timed out: '+label) from error
                (raw/(label+'.stdout.csv')).write_text(result.stdout)
                (raw/(label+'.stderr.log')).write_text(result.stderr)
                save_json(raw/(label+'.json'),dict(command=command,returncode=result.returncode))
                if result.returncode:raise RuntimeError('trial failed (exit %d): %s'%(result.returncode,label))
                for parsed in parse_output(result.stdout,task['shape'],task['kv_heads']):
                    row={k:task[k] for k in ('trial','seed','order')};row['iterations']=iterations;row.update(parsed)
                    writer.writerow(row);samples.append(row)
                stream.flush();manifest['completed_trials']=index;save_json(destination/'manifest.json',manifest)
                print('Completed Split-KV %d/%d: %s'%(index,len(tasks),label),flush=True)
        summary=summarize(samples)
        with (destination/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
        manifest.update(status='complete',end_utc=now());save_json(destination/'manifest.json',manifest)
        return summary
    except BaseException as error:
        manifest.update(status='failed',end_utc=now(),error=str(error));save_json(destination/'manifest.json',manifest)
        raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--trials',type=int,default=4);parser.add_argument('--iterations',type=int,default=20)
    parser.add_argument('--profile',choices=('training','heldout','gqa'),default='training')
    args=parser.parse_args();run_suite(args.executable,args.output,args.trials,args.iterations,
                                      shapes=GQA_SHAPES if args.profile=='gqa' else HELDOUT_SHAPES if args.profile=='heldout' else SHAPES)

if __name__=='__main__':main()
