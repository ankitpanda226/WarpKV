"""Required GPU FP16, wrapped eviction/refill, and native batch validation."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import pack_kv,empty_kv_cache,append_kv_,evict_kv_,unpack_kv,paged_decode,batch_paged_decode,dense_reference
if not torch.cuda.is_available():raise SystemExit('CUDA is required; feature checks may not skip')
torch.set_num_threads(4)
checks=0;worst=0.
def check(got,want):
    global checks,worst
    torch.testing.assert_close(got.cpu(),want,atol=2e-5,rtol=2e-3)
    worst=max(worst,(got.cpu()-want).abs().max().item());checks+=1
with torch.inference_mode():
    for dtype in (torch.float32,torch.float16):
        for qdtype in (torch.float32,torch.float16):
            generator=torch.Generator().manual_seed(997)
            queries=(torch.rand(3,8,33,generator=generator)-.5).to(qdtype)
            caches=[];dense=[]
            stream=torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for index,(kv,t,cap) in enumerate(((2,1,17),(1,17,19),(4,65,81))):
                    key=(torch.rand(kv,t,33,generator=generator)-.5).to(dtype);value=-key
                    cache=pack_kv(key,value,device='cuda',capacity=cap)
                    if index:
                        drop=t//2;evict_kv_(cache,drop);key=key[:,drop:];value=value[:,drop:]
                        n=cap-cache.tokens
                        incoming=(torch.rand(kv,n,66,generator=generator)-.5).to(dtype).cuda()[:,:,::2]
                        append_kv_(cache,incoming,-incoming,backend='cuda')
                        key=torch.cat((key,incoming.cpu()),dim=1);value=torch.cat((value,-incoming.cpu()),dim=1)
                    caches.append(cache);dense.append((key,value))
                    for got,want in zip(unpack_kv(cache),(key,value)):torch.testing.assert_close(got.cpu(),want,atol=0,rtol=0)
                    for split in (1,2,4,8,'auto'):check(paged_decode(queries[index].cuda(),cache,split),dense_reference(queries[index],key,value))
                output=batch_paged_decode(queries.cuda(),caches)
                assert output.dtype==torch.float32
                for index,(k,v) in enumerate(dense):check(output[index],dense_reference(queries[index],k,v))
            stream.synchronize()
            # Repeated eviction/refill wraps at capacity 19, not padded page size 32.
            cache=empty_kv_cache(1,7,19,device='cuda',dtype=dtype);key=torch.empty(1,0,7,dtype=dtype)
            q=torch.ones(4,7,dtype=qdtype)
            for cycle in range(6):
                n=19-cache.tokens;incoming=torch.full((1,n,7),cycle/16,dtype=dtype)
                append_kv_(cache,incoming.cuda(),(-incoming).cuda(),backend='cuda');key=torch.cat((key,incoming),dim=1)
                check(paged_decode(q.cuda(),cache),dense_reference(q,key,-key))
                evict_kv_(cache,1+cycle);key=key[:,1+cycle:]
            evict_kv_(cache,cache.tokens)
            try:paged_decode(q.cuda(),cache)
            except ValueError:pass
            else:raise AssertionError('empty evicted cache accepted')
    # Native batch and scalar paths at maximum token count/dimension with rounded FP16 inputs.
    k=(torch.rand(1,8192,256)-.5).half();v=-k;q=(torch.rand(4,256)-.5).half()
    cache=pack_kv(k,v,device='cuda');reference=dense_reference(q,k,v)
    check(paged_decode(q.cuda(),cache,8),reference)
    check(batch_paged_decode(q.unsqueeze(0).cuda(),[cache])[0],reference)
    # Batch bounds and one-token partitions across all 32 sequence slots.
    caches=[pack_kv(torch.zeros(1,1,1),torch.full((1,1,1),i/32),device='cuda') for i in range(32)]
    output=batch_paged_decode(torch.ones(32,1,1,device='cuda'),caches)
    check(output,torch.arange(32,dtype=torch.float32).reshape(32,1,1)/32)
assert checks==99,checks
print('CACHE_FEATURES '+json.dumps(dict(status='passed',checks=checks,max_abs_error=worst,device=torch.cuda.get_device_name(0),torch=torch.__version__)),flush=True)
