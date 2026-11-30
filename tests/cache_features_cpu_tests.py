"""Real CPU Torch ring-cache, FP16 storage and batch contract checks."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import empty_kv_cache,append_kv_,evict_kv_,pack_kv,unpack_kv,batch_paged_decode

class CacheFeatures(unittest.TestCase):
    def test_ring_eviction_and_refill(self):
        for dtype in (torch.float32,torch.float16):
            cache=empty_kv_cache(2,7,19,dtype=dtype);expected=torch.empty(2,0,7,dtype=dtype)
            pointers=tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table))
            for cycle in range(8):
                count=19-cache.tokens
                k=torch.arange(2*count*7).reshape(2,count,7).to(dtype)+cycle
                append_kv_(cache,k,-k);expected=torch.cat((expected,k),dim=1)
                for got,want in zip(unpack_kv(cache),(expected,-expected)):torch.testing.assert_close(got,want,atol=0,rtol=0)
                self.assertEqual(tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table)),pointers)
                drop=1+cycle%17;evict_kv_(cache,drop);expected=expected[:,drop:]
                torch.testing.assert_close(unpack_kv(cache)[0],expected,atol=0,rtol=0)
            evict_kv_(cache,cache.tokens);self.assertEqual(cache.tokens,0)
            self.assertEqual(unpack_kv(cache)[0].shape,(2,0,7))
            for n in (0,True,1):
                with self.assertRaises(ValueError):evict_kv_(cache,n)

    def test_half_payload_and_quantization(self):
        source=torch.linspace(-.5,.5,2*17*7).reshape(2,17,7)
        half=pack_kv(source.half(),source.half(),capacity=65);full=pack_kv(source,source,capacity=65)
        self.assertEqual(half.kv_bytes*2,full.kv_bytes)
        torch.testing.assert_close(unpack_kv(half)[0],source.half(),atol=0,rtol=0)
        with self.assertRaises(TypeError):append_kv_(half,source[:,:1],source[:,:1])
        with self.assertRaises(TypeError):empty_kv_cache(2,7,65,dtype=torch.float64)

    def test_batch_contract(self):
        cache=empty_kv_cache(1,7,17);append_kv_(cache,torch.ones(1,1,7),torch.ones(1,1,7))
        with self.assertRaisesRegex(ValueError,'CUDA'):batch_paged_decode(torch.ones(1,2,7),[cache])
        for q,caches in ((torch.ones(2,7),[cache]),(torch.ones(2,2,7),[cache]),(torch.ones(0,2,7),[])):
            with self.assertRaises(ValueError):batch_paged_decode(q,caches)

if __name__=='__main__':unittest.main()
