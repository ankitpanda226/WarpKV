"""Compact CUDA bridge probes for Compute Sanitizer; no benchmark timing."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))

# Standard-library metadata is importable by the CPU runner without importing Torch.
EXPECTED={'bridge':dict(append_calls=0,decode_calls=20),
          'append':dict(append_calls=12,decode_calls=20)}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=EXPECTED,required=True);args=parser.parse_args()
    import torch
    from warpkv_torch import pack_kv,empty_kv_cache,append_kv_,paged_decode,make_workspace,dense_reference
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required; sanitizer probes may not skip')
    state=dict(case=args.case,append_calls=0,decode_calls=0,max_abs_error=0.,roundtrip_checks=0)
    def decode(q,cache,split='auto',reuse=False):
        # Leave scratch/output uninitialized so initcheck can observe missing writes.
        workspace=make_workspace(q,cache,split) if reuse else None
        got=paged_decode(q,cache,split,workspace);state['decode_calls']+=1
        return got
    def check(got,reference):
        got=got.cpu();torch.testing.assert_close(got,reference,atol=2e-5,rtol=2e-3)
        state['max_abs_error']=max(state['max_abs_error'],(got-reference).abs().max().item())
    def append(cache,k,v):
        append_kv_(cache,k,v,backend='cuda');state['append_calls']+=1
    def roundtrip(cache,k,v):
        # Read physical tensors back, then gather on CPU: no GPU reference kernel.
        table=cache._table.cpu().long().flatten();pages=cache._table.shape[1]
        for physical,expected in ((cache._k,k),(cache._v,v)):
            dense=physical.cpu().index_select(0,table).reshape(cache.kv_heads,pages*16,cache.dim)[:,:cache.tokens]
            torch.testing.assert_close(dense,expected,atol=0,rtol=0)
        state['roundtrip_checks']+=1
    generator=torch.Generator().manual_seed(981)
    with torch.inference_mode():
        if args.case=='bridge':
            for h,kv,t,d in ((1,1,1,1),(8,2,17,33),(8,1,33,256),(32,8,65,7)):
                qcpu=torch.rand(h,d,generator=generator)-.5
                kcpu=torch.rand(kv,t,d,generator=generator)-.5;vcpu=torch.rand(kv,t,d,generator=generator)-.5
                reference=dense_reference(qcpu,kcpu,vcpu)
                q=qcpu.cuda();cache=pack_kv(kcpu,vcpu,device=q.device,capacity=t+16)
                for split in (1,2,4,8):check(decode(q,cache,split,reuse=True),reference)
                check(decode(q,cache),reference);roundtrip(cache,kcpu,vcpu)
        else:
            # Chunked, strided K and V, queued on a non-default stream.
            h,kv,t,d=8,2,65,33
            kbase=torch.rand(kv,t,d*2,generator=generator)-.5
            vbase=torch.rand(kv,d,t,generator=generator)-.5
            kcpu=kbase[:,:,::2];vcpu=vbase.transpose(1,2);qcpu=torch.rand(h,d,generator=generator)-.5
            stream=torch.cuda.Stream();outputs=[]
            with torch.cuda.stream(stream):
                k=kbase.cuda()[:,:,::2];v=vbase.cuda().transpose(1,2);q=qcpu.cuda()
                cache=empty_kv_cache(kv,d,t,device=q.device)
                pointers=tuple(x.data_ptr() for x in (cache._k,cache._v,cache._table));start=0
                for end in (1,15,16,17,31,32,33,64,65):
                    append(cache,k[:,start:end],v[:,start:end])
                    assert pointers==tuple(x.data_ptr() for x in (cache._k,cache._v,cache._table))
                    for split in (8,'auto'):outputs.append((end,decode(q,cache,split)))
                    start=end
            stream.synchronize()
            for end,got in outputs:check(got,dense_reference(qcpu,kcpu[:,:end],vcpu[:,:end]))
            roundtrip(cache,kcpu,vcpu)
            # Full capacity, broadcast input strides, and max token count decode.
            kcpu=torch.full((1,8192,7),.25);vcpu=torch.full((1,8192,7),-.5);qcpu=torch.ones(4,7)
            k=kcpu[:,:1].cuda().expand(1,8192,7);v=vcpu[:,:1].cuda().expand(1,8192,7)
            cache=empty_kv_cache(1,7,8192,device=k.device);append(cache,k,v)
            check(decode(qcpu.cuda(),cache,8),dense_reference(qcpu,kcpu,vcpu));roundtrip(cache,kcpu,vcpu)
            before=cache.tokens
            try:append_kv_(cache,k[:,:1],v[:,:1],backend='cuda')
            except ValueError:pass
            else:raise AssertionError('overflow accepted')
            assert cache.tokens==before;roundtrip(cache,kcpu,vcpu)
            # Explicit producer/consumer coordination, without global serialization.
            kcpu=torch.rand(1,17,7,generator=generator);vcpu=torch.rand(1,17,7,generator=generator);qcpu=torch.ones(4,7)
            producer=torch.cuda.Stream();consumer=torch.cuda.Stream()
            with torch.cuda.stream(producer):
                k=kcpu.cuda();v=vcpu.cuda();cache=empty_kv_cache(1,7,17,device=k.device)
                append(cache,k[:,:16],v[:,:16])
            consumer.wait_stream(producer)
            with torch.cuda.stream(consumer):
                append(cache,k[:,16:],v[:,16:]);got=decode(qcpu.cuda(),cache)
            consumer.synchronize();check(got,dense_reference(qcpu,kcpu,vcpu));roundtrip(cache,kcpu,vcpu)
    torch.cuda.synchronize()
    for key,value in EXPECTED[args.case].items():assert state[key]==value,(key,state)
    state.update(status='passed',torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0))
    print('SANITIZER_PROBE '+json.dumps(state),flush=True)

if __name__=='__main__':main()
