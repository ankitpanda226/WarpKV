#!/usr/bin/env python3
"""Matched eager Torch comparison. GPU trial workers import Torch; supervisor does not."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

SHAPES=((1,1,1,1),(8,8,17,33),(8,2,129,64),(16,4,513,128),(32,8,2048,64),(8,1,8192,256))
BACKENDS=('warpkv_eager','warpkv_preallocated','torch_sdpa_math')
FIELDS=('trial','seed','order','iterations','query_heads','kv_heads','tokens','dim','backend','splits','cuda_event_ms','host_wall_ms','max_abs_error','input_kv_bytes','custom_scratch_bytes')

def now():return datetime.now(timezone.utc).isoformat()

def save_json(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)

def run_trial(shape,seed,iterations,order):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from torch.nn.functional import scaled_dot_product_attention
    from warpkv_torch import pack_kv,paged_decode,make_workspace,dense_reference,selected_splits
    if not torch.cuda.is_available():raise RuntimeError('GPU worker requires CUDA')
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    h,kv,t,d=shape;generator=torch.Generator().manual_seed(seed)
    qcpu=torch.rand((h,d),generator=generator,dtype=torch.float32)-.5
    kcpu=torch.rand((kv,t,d),generator=generator,dtype=torch.float32)-.5;vcpu=torch.rand((kv,t,d),generator=generator,dtype=torch.float32)-.5
    reference=dense_reference(qcpu,kcpu,vcpu);split=selected_splits(t)
    def validate(output):
        actual=output.cpu();torch.testing.assert_close(actual,reference,atol=2e-5,rtol=2e-3)
        return (actual-reference).abs().max().item()
    with torch.cuda.device(0),torch.inference_mode(),sdpa_kernel([SDPBackend.MATH]):
        torch.cuda.synchronize();start=time.perf_counter()
        q=qcpu.cuda();k=kcpu.cuda();v=vcpu.cuda();torch.cuda.synchronize()
        transfer_ms=(time.perf_counter()-start)*1000
        start=time.perf_counter();cache=pack_kv(k,v);torch.cuda.synchronize();packing_ms=(time.perf_counter()-start)*1000
        fixed_errors=[]
        for fixed in (1,2,4,8):
            workspace=make_workspace(q,cache,fixed);workspace.output.fill_(float('nan'));workspace._partial.fill_(float('nan'))
            fixed_errors.append(validate(paged_decode(q,cache,fixed,workspace)))
        workspace=make_workspace(q,cache,split)
        qview=q[None,:,None,:];kview=k[None];vview=v[None]
        def math_sdpa():
            return scaled_dot_product_attention(qview,kview,vview,dropout_p=0.0,is_causal=False,enable_gqa=h!=kv)[0,:,0,:]
        functions={'warpkv_eager':lambda:paged_decode(q,cache,split),
                   'warpkv_preallocated':lambda:paged_decode(q,cache,split,workspace),
                   'torch_sdpa_math':math_sdpa}
        for function in functions.values():validate(function())
        rows=[];stream=torch.cuda.current_stream()
        for position in range(3):
            backend=BACKENDS[(position+order-1)%3];function=functions[backend]
            for _ in range(5):result=function()
            stream.synchronize();begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            wall=time.perf_counter();begin.record(stream)
            for _ in range(iterations):result=function()
            end.record(stream);end.synchronize();wall_ms=(time.perf_counter()-wall)*1000/iterations
            event_ms=begin.elapsed_time(end)/iterations;error=validate(result)
            custom=backend!='torch_sdpa_math'
            rows.append(dict(backend=backend,splits=split if custom else None,cuda_event_ms=event_ms,host_wall_ms=wall_ms,
                max_abs_error=error,input_kv_bytes=cache.kv_bytes if custom else (k.numel()+v.numel())*4,
                custom_scratch_bytes=h*split*(d+2)*4 if custom else None))
        return dict(shape=list(shape),seed=seed,iterations=iterations,order=order,rows=rows,
            transfer_host_wall_ms=transfer_ms,packing_host_wall_ms=packing_ms,fixed_split_max_abs_error=max(fixed_errors),
            torch_version=torch.__version__,torch_cuda=torch.version.cuda,python=sys.version,
            device=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
            tf32_allowed=torch.backends.cuda.matmul.allow_tf32,sdpa_backend='MATH',dropout_p=0.0,is_causal=False,
            gqa_enabled=h!=kv,selected_policy='tokens-v1')

def validate_trial(result,task,iterations):
    if result['shape']!=task['shape'] or result['seed']!=task['seed'] or result['order']!=task['order'] or result['iterations']!=iterations:raise ValueError('trial identity mismatch')
    if result['sdpa_backend']!='MATH' or result['tf32_allowed'] or result['dropout_p']!=0 or result['is_causal']:raise ValueError('unexpected baseline settings')
    h,kv,t,d=task['shape'];split=1 if t==1 else 4 if t<=32 else 8
    if result['gqa_enabled']!=(h!=kv) or result['selected_policy']!='tokens-v1':raise ValueError('GQA or selection metadata mismatch')
    expected_order=[BACKENDS[(position+task['order']-1)%3] for position in range(3)]
    if [r['backend'] for r in result['rows']]!=expected_order:raise ValueError('missing/duplicate backend or wrong rotation')
    for key in ('transfer_host_wall_ms','packing_host_wall_ms','fixed_split_max_abs_error'):
        if not math.isfinite(result[key]) or result[key]<0:raise ValueError('invalid preparation/reference metric')
    for row in result['rows']:
        for key in ('cuda_event_ms','host_wall_ms','max_abs_error'):
            if not math.isfinite(row[key]) or row[key]<0 or (key.endswith('_ms') and row[key]==0):raise ValueError('invalid result metric')
        custom=row['backend']!='torch_sdpa_math'
        if row['splits']!=(split if custom else None):raise ValueError('split policy mismatch')
        if row['custom_scratch_bytes']!=(h*split*(d+2)*4 if custom else None):raise ValueError('scratch mismatch')
        expected_bytes=kv*((t+15)//16)*16*d*8 if custom else kv*t*d*8
        if row['input_kv_bytes']!=expected_bytes:raise ValueError('input storage mismatch')
    return result['rows']

def quantile(values,q):
    values=sorted(values);p=(len(values)-1)*q;lo=int(p);hi=math.ceil(p)
    return values[lo]+(values[hi]-values[lo])*(p-lo)

def summarize(rows):
    groups={}
    for row in rows:
        key=tuple(int(row[k]) for k in ('query_heads','kv_heads','tokens','dim'))+(row['backend'],)
        groups.setdefault(key,[]).append(row)
    summary=[]
    for (h,kv,t,d,backend),samples in sorted(groups.items()):
        times=[float(r['cuda_event_ms']) for r in samples]
        summary.append(dict(query_heads=h,kv_heads=kv,tokens=t,dim=d,backend=backend,trials=len(samples),
            median_cuda_event_ms=statistics.median(times),min_cuda_event_ms=min(times),p25_cuda_event_ms=quantile(times,.25),
            p75_cuda_event_ms=quantile(times,.75),max_cuda_event_ms=max(times),
            median_host_wall_ms=statistics.median(float(r['host_wall_ms']) for r in samples),
            max_abs_error=max(float(r['max_abs_error']) for r in samples),
            input_kv_bytes=int(samples[0]['input_kv_bytes']),
            custom_scratch_bytes=None if samples[0]['custom_scratch_bytes'] in ('',None) else int(samples[0]['custom_scratch_bytes']),
            splits=None if samples[0]['splits'] in ('',None) else int(samples[0]['splits'])))
    for row in summary:
        baseline=next(r for r in summary if (r['query_heads'],r['kv_heads'],r['tokens'],r['dim'],r['backend'])==(row['query_heads'],row['kv_heads'],row['tokens'],row['dim'],'torch_sdpa_math'))
        row['speedup_over_sdpa_math']=baseline['median_cuda_event_ms']/row['median_cuda_event_ms']
    return summary

def run_suite(destination,trials=6,iterations=20,shapes=SHAPES,timeout=240):
    if trials not in range(6,100,3) or not 1<=iterations<=10000:raise ValueError('trials must be a multiple of three in [6,99]; invalid iterations')
    if not shapes or len(set(shapes))!=len(shapes) or any(len(s)!=4 or not 1<=s[0]<=32 or not 1<=s[1]<=s[0] or s[0]%s[1] or not 1<=s[2]<=8192 or not 1<=s[3]<=256 for s in shapes):raise ValueError('invalid shapes')
    library=Path(os.environ['WARPKV_LIBRARY']).resolve()
    if not library.is_file():raise FileNotFoundError(library)
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=False);raw=destination/'raw';raw.mkdir()
    tasks=[dict(shape=list(s),trial=trial,seed=5000+trial,order=(trial-1)%3+1) for s in shapes for trial in range(1,trials+1)]
    random.Random(20261129).shuffle(tasks)
    manifest=dict(schema_version=1,status='running',start_utc=now(),completed_trials=0,tasks=tasks,iterations=iterations,
        library=str(library),library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),backends=BACKENDS,warmups=5,
        reference='CPU FP64 dot product, stable softmax and weighted sum on exact original FP32 data',
        timing='CUDA events include inter-launch GPU idle gaps; host-wall loop+end synchronization also reported; prepared inputs',
        allocation='eager WarpKV and SDPA allocate outputs per call; preallocated WarpKV reuses output/scratch; internal SDPA allocations included',
        baseline='FP32 SDPA MATH explicitly selected, TF32 off, dropout=0, is_causal=False; native enable_gqa for shared KV',
        preparation='CPU generation/reference excluded; dense H2D transfers and GPU page packing timed separately with synchronization')
    save_json(destination/'manifest.json',manifest);samples=[]
    try:
        with (destination/'trials.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
            for index,task in enumerate(tasks,1):
                command=[sys.executable,str(Path(__file__).resolve()),'--trial',*map(str,task['shape']),'--seed',str(task['seed']),'--iterations',str(iterations),'--order',str(task['order'])]
                label='%03d_%s_trial%d'%(index,'x'.join(map(str,task['shape'])),task['trial'])
                try:result=subprocess.run(command,capture_output=True,text=True,timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    for suffix,value in (('stdout.json',error.stdout),('stderr.log',error.stderr)):
                        if isinstance(value,bytes):value=value.decode(errors='replace')
                        (raw/(label+'.'+suffix)).write_text(value or '')
                    save_json(raw/(label+'.json'),dict(command=command,status='timeout'))
                    raise RuntimeError('trial timed out: '+label) from error
                (raw/(label+'.stdout.json')).write_text(result.stdout);(raw/(label+'.stderr.log')).write_text(result.stderr)
                save_json(raw/(label+'.json'),dict(command=command,returncode=result.returncode))
                if result.returncode:raise RuntimeError('trial failed (exit %d): %s'%(result.returncode,label))
                decoded=json.loads(result.stdout)
                for parsed in validate_trial(decoded,task,iterations):
                    row=dict(trial=task['trial'],seed=task['seed'],order=task['order'],iterations=iterations,
                        query_heads=task['shape'][0],kv_heads=task['shape'][1],tokens=task['shape'][2],dim=task['shape'][3]);row.update(parsed)
                    samples.append(row);writer.writerow(row)
                stream.flush();manifest['completed_trials']=index;save_json(destination/'manifest.json',manifest)
                print('Completed Torch %d/%d: %s'%(index,len(tasks),label),flush=True)
        summary=summarize(samples)
        with (destination/'summary.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
        manifest.update(status='complete',end_utc=now());save_json(destination/'manifest.json',manifest)
        return summary
    except BaseException as error:
        manifest.update(status='failed',end_utc=now(),error=str(error));save_json(destination/'manifest.json',manifest);raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',nargs=4,type=int);parser.add_argument('--seed',type=int,default=5001)
    parser.add_argument('--iterations',type=int,default=20);parser.add_argument('--order',type=int,default=1)
    parser.add_argument('--trials',type=int,default=6);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.trial:print(json.dumps(run_trial(tuple(args.trial),args.seed,args.iterations,args.order)))
    elif args.output:run_suite(args.output,args.trials,args.iterations)
    else:parser.error('--output or --trial required')

if __name__=='__main__':main()
