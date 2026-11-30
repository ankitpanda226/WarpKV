"""Required GPU validation of the fused append C ABI; no silent CUDA skip."""
from pathlib import Path
import ctypes
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import empty_kv_cache,append_kv_,unpack_kv,paged_decode,dense_reference,_library

torch.set_num_threads(4)
if not torch.cuda.is_available():raise SystemExit('CUDA is required for fused append checks')

# Different K/V strides (including stride-zero broadcast) and all page boundaries.
for kv,dim in ((1,1),(2,7),(8,33),(4,128),(1,256),(32,3)):
    generator=torch.Generator().manual_seed(971)
    qcpu=torch.rand(32,dim,generator=generator)
    kcpu=torch.rand(kv,65,dim,generator=generator)
    vcpu=torch.rand(kv,65,dim,generator=generator)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),torch.inference_mode():
        # Column-strided K and transposed V force independent stride handling.
        kbase=torch.empty(kv,65,dim*2,device='cuda');k=kbase[:,:,::2];k.copy_(kcpu)
        v=vcpu.transpose(1,2).contiguous().cuda().transpose(1,2)
        q=qcpu.cuda();cache=empty_kv_cache(kv,dim,65,device=q.device)
        pointers=tuple(x.data_ptr() for x in (cache._k,cache._v,cache._table))
        outputs=[];start=0
        for end in (1,15,16,17,31,32,33,64,65):
            append_kv_(cache,k[:,start:end],v[:,start:end],backend='cuda')
            assert pointers==tuple(x.data_ptr() for x in (cache._k,cache._v,cache._table))
            # Keep all work queued on the side stream until after the loop.
            outputs.append((end,paged_decode(q,cache).clone()))
            start=end
        dense=unpack_kv(cache)
    stream.synchronize()
    for got,expected in zip(dense,(kcpu,vcpu)):torch.testing.assert_close(got.cpu(),expected,atol=0,rtol=0)
    for end,got in outputs:
        torch.testing.assert_close(got.cpu(),dense_reference(qcpu,kcpu[:,:end],vcpu[:,:end]),atol=2e-5,rtol=2e-3)
    print('Passed fused strided append',kv,dim,flush=True)

with torch.inference_mode():
    # Fill the full supported capacity in one multi-page append, from expanded views.
    k=torch.tensor([[[3.]]],device='cuda').expand(2,8192,1)
    v=torch.tensor([[[-2.]]],device='cuda').expand(2,8192,1)
    cache=empty_kv_cache(2,1,8192,device=k.device)
    append_kv_(cache,k,v,backend='cuda')
    for got,expected in zip(unpack_kv(cache),(k,v)):torch.testing.assert_close(got,expected,atol=0,rtol=0)
    before=cache._k.clone(),cache._v.clone()
    try:append_kv_(cache,k[:,:1],v[:,:1],backend='cuda')
    except ValueError:pass
    else:raise AssertionError('capacity overflow accepted')
    assert cache.tokens==8192
    for got,expected in zip((cache._k,cache._v),before):torch.testing.assert_close(got,expected,atol=0,rtol=0)

    # Producer and consumer streams explicitly coordinate through normal waits.
    producer=torch.cuda.Stream();consumer=torch.cuda.Stream()
    with torch.cuda.stream(producer):
        cache=empty_kv_cache(1,7,17,device='cuda');k=torch.rand(1,17,7,device='cuda');v=torch.rand_like(k)
        append_kv_(cache,k[:,:16],v[:,:16],backend='cuda')
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        append_kv_(cache,k[:,16:],v[:,16:],backend='cuda')
        got=unpack_kv(cache)
    consumer.synchronize()
    for actual,expected in zip(got,(k,v)):torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    # Native validation must reject malformed scalar contracts without launching.
    lib=_library();error=ctypes.create_string_buffer(1024)
    ptrs=[ctypes.c_void_p(t.data_ptr()) for t in (k,v,cache._k,cache._v,cache._table)]
    for start,count,capacity,pages in ((-1,1,17,2),(17,1,17,2),(0,0,17,2),(0,1,17,1),(0,1,8193,513)):
        result=lib.warpkv_append_cuda(*ptrs,1,start,count,7,pages,capacity,k.device.index,
            *k.stride(),*v.stride(),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),error,len(error))
        assert result!=0 and b'invalid WarpKV append' in error.value
    assert cache.tokens==17
print('Fused append GPU checks passed',flush=True)
