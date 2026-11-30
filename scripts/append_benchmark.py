#!/usr/bin/env python3
"""Separate append/repack study: synchronized wall time for a growing prefix."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

SHAPES=((8,2,15,64),(16,4,513,128),(8,1,2048,256))
STEPS=33

def paths_for(trial,fused=False):
    if not fused:return ['append','repack'] if trial%2==0 else ['repack','append']
    paths=['append_cuda','append_torch','repack'];offset=trial%3
    return paths[offset:]+paths[:offset]

def validate_record(record,shape,trial,fused=False):
    order=paths_for(trial,fused)
    if (record['shape']!=list(shape) or record['trial']!=trial or record['seed']!=6100+trial or
        record['steps']!=STEPS or record['splits']!=8 or record['order']!=order or
        [row['path'] for row in record['rows']]!=order):raise ValueError('worker identity/protocol mismatch')
    for row in record['rows']:
        if not math.isfinite(row['sequence_wall_ms']) or row['sequence_wall_ms']<=0:raise ValueError('invalid timing')
    errors=record['validation_errors'] if fused else {'append':record['max_abs_error']}
    if fused and set(errors)!={'cuda','torch'}:raise ValueError('missing append validation')
    for error in errors.values():
        if not math.isfinite(error) or not 0<=error<=2e-5:raise ValueError('invalid validation error')

def worker(shape,trial,fused=False):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
    import torch
    from warpkv_torch import pack_kv,append_kv_,paged_decode,make_workspace,dense_reference
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    h,kv,initial,d=shape;total=initial+STEPS
    generator=torch.Generator().manual_seed(6100+trial)
    qcpu=torch.rand(h,d,generator=generator)-.5
    kcpu=torch.rand(kv,total,d,generator=generator)-.5;vcpu=torch.rand(kv,total,d,generator=generator)-.5
    with torch.inference_mode():
        q=qcpu.cuda();k=kcpu.cuda();v=vcpu.cuda()
        errors={}
        # All growing-prefix outputs checked independently, outside timing.
        for backend in (('cuda','torch') if fused else ('torch',)):
            cache=pack_kv(k[:,:initial],v[:,:initial],capacity=total)
            pointers=tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table))
            errors[backend]=0.
            for end in range(initial+1,total+1):
                append_kv_(cache,k[:,end-1:end],v[:,end-1:end],backend=backend)
                got=paged_decode(q,cache,8).cpu();reference=dense_reference(qcpu,kcpu[:,:end],vcpu[:,:end])
                torch.testing.assert_close(got,reference,atol=2e-5,rtol=2e-3)
                errors[backend]=max(errors[backend],(got-reference).abs().max().item())
                assert pointers==tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table))
        workspace=make_workspace(q,cache,8)
        final_reference=dense_reference(qcpu,kcpu,vcpu)
        def sequence(mode):
            # Initial packing/allocation is preparation for both paths.
            state=pack_kv(k[:,:initial],v[:,:initial],capacity=None if mode=='repack' else total)
            torch.cuda.synchronize();start=time.perf_counter()
            for end in range(initial+1,total+1):
                if mode!='repack':append_kv_(state,k[:,end-1:end],v[:,end-1:end],backend='cuda' if mode=='append_cuda' else 'torch')
                else:state=pack_kv(k[:,:end],v[:,:end])
                output=paged_decode(q,state,8,workspace)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            torch.testing.assert_close(output.cpu(),final_reference,atol=2e-5,rtol=2e-3)
            return elapsed
        order=paths_for(trial,fused)
        for mode in order:sequence(mode) # One full sequence warmup for each path.
        rows=[dict(path=mode,sequence_wall_ms=sequence(mode)) for mode in order]
    return dict(shape=shape,trial=trial,seed=6100+trial,steps=STEPS,order=order,
                splits=8,max_abs_error=max(errors.values()),validation_errors=errors,rows=rows,torch=torch.__version__,
                cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),
                timing='synchronized host wall for 33 append-or-repack plus decode calls; initial packing excluded')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--worker',nargs=4,type=int);parser.add_argument('--trial',type=int,default=0)
    parser.add_argument('--fused',action='store_true')
    args=parser.parse_args()
    if args.worker is not None:
        print(json.dumps(worker(tuple(args.worker),args.trial,args.fused)));return
    if args.output is None:parser.error('--output is required')
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    library=Path(__import__('os').environ['WARPKV_LIBRARY'])
    manifest=dict(status='running',shapes=SHAPES,steps=STEPS,trials=6,study='cuda-torch-repack' if args.fused else 'torch-repack',
                  library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),completed=[])
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    try:
        for index,shape in enumerate(SHAPES):
            for trial in range(6):
                stem=f'shape-{index}-trial-{trial}'
                command=[sys.executable,str(Path(__file__).resolve()),'--worker',*map(str,shape),'--trial',str(trial)]
                if args.fused:command.append('--fused')
                (out/(stem+'-command.json')).write_text(json.dumps(command)+'\n')
                # Redirect directly to files so partial evidence survives timeouts.
                with (out/(stem+'.json')).open('w') as stdout,(out/(stem+'.stderr')).open('w') as stderr:
                    result=subprocess.run(command,stdout=stdout,stderr=stderr,timeout=240)
                (out/(stem+'-returncode.txt')).write_text(str(result.returncode)+'\n')
                if result.returncode:raise RuntimeError(stem+' failed')
                record=json.loads((out/(stem+'.json')).read_text())
                validate_record(record,shape,trial,args.fused)
                manifest['completed'].append(stem);save();print('Completed',stem,flush=True)
        manifest['status']='complete';save()
    except BaseException as error:
        manifest.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
