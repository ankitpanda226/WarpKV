"""Real CPU Torch checks for packing, independent references and API contracts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import pack_kv,unpack_kv,dense_reference,paged_decode,selected_splits,empty_kv_cache,append_kv_

class TorchCpuTests(unittest.TestCase):
    def test_page_layout_and_roundtrip(self):
        key=torch.arange(2*17*7,dtype=torch.float32).reshape(2,17,7);value=-key
        cache=pack_kv(key,value);k,v=unpack_kv(cache)
        torch.testing.assert_close(k,key,rtol=0,atol=0);torch.testing.assert_close(v,value,rtol=0,atol=0)
        self.assertEqual(cache._table.tolist(),[[3,2],[1,0]])
        self.assertEqual(cache._table.dtype,torch.int32);self.assertEqual(cache.kv_bytes,3584)
        torch.testing.assert_close(cache._k[3],key[0,:16],rtol=0,atol=0)
        self.assertEqual(torch.count_nonzero(cache._k[2,1:]).item(),0)
        key.fill_(999);self.assertFalse(torch.equal(unpack_kv(cache)[0],key))

    def test_incremental_pages_and_capacity(self):
        key=torch.arange(2*65*7,dtype=torch.float32).reshape(2,65,7);value=-key
        cache=empty_kv_cache(2,7,65)
        pointers=tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table))
        self.assertEqual(unpack_kv(cache)[0].shape,(2,0,7))
        with self.assertRaisesRegex(ValueError,'empty'):paged_decode(torch.zeros(4,7),cache)
        start=0
        for end in (1,15,16,17,31,32,33,64,65):
            self.assertIs(append_kv_(cache,key[:,start:end],value[:,start:end]),cache)
            self.assertEqual(cache.tokens,end)
            self.assertEqual(tuple(t.data_ptr() for t in (cache._k,cache._v,cache._table)),pointers)
            for got,expected in zip(unpack_kv(cache),(key[:,:end],value[:,:end])):
                torch.testing.assert_close(got,expected,atol=0,rtol=0)
            start=end
        before=cache._k.clone(),cache._v.clone()
        for k,v,error in ((key[:,:1],value[:,:1],ValueError),
                          (key[:,:0],value[:,:0],ValueError),
                          (key[:,:1].half(),value[:,:1],TypeError),
                          (key[:,:1].clone().requires_grad_(),value[:,:1],ValueError),
                          (key[:1,:1],value[:1,:1],ValueError)):
            with self.assertRaises(error):append_kv_(cache,k,v)
            self.assertEqual(cache.tokens,65)
            torch.testing.assert_close(cache._k,before[0],atol=0,rtol=0)
            torch.testing.assert_close(cache._v,before[1],atol=0,rtol=0)
        fresh=empty_kv_cache(2,7,65)
        for backend in ('cuda','invalid'):
            with self.assertRaises(ValueError):append_kv_(fresh,key[:,:1],value[:,:1],backend=backend)
            self.assertEqual(fresh.tokens,0)
            self.assertEqual(torch.count_nonzero(fresh._k).item(),0)
        reserved=pack_kv(key[:,:17],value[:,:17],capacity=65)
        append_kv_(reserved,key[:,17:],value[:,17:])
        torch.testing.assert_close(unpack_kv(reserved)[0],key,atol=0,rtol=0)
        self.assertEqual(reserved.kv_bytes,2*2*80*7*4)
        for capacity in (0,16,8193,True):
            with self.assertRaises(ValueError):pack_kv(key[:,:17],value[:,:17],capacity=capacity)
        for args in ((0,7,65),(2,257,65),(2,7,True)):
            with self.assertRaises(ValueError):empty_kv_cache(*args)

    def test_known_gqa_and_mqa(self):
        query=torch.tensor([[1.],[2.],[3.],[4.]])
        key=torch.zeros((2,2,1));value=torch.tensor([[[2.],[6.]],[[10.],[14.]]])
        torch.testing.assert_close(dense_reference(query,key,value),torch.tensor([[4.],[4.],[12.],[12.]]),rtol=0,atol=0)
        torch.testing.assert_close(dense_reference(query,key[:1],value[:1]),torch.full((4,1),4.),rtol=0,atol=0)

    def test_inference_contracts(self):
        cache=pack_kv(torch.zeros(2,17,7),torch.zeros(2,17,7));q=torch.zeros(4,7)
        with self.assertRaisesRegex(ValueError,'CUDA'):paged_decode(q,cache)
        with self.assertRaisesRegex(ValueError,'contiguous'):paged_decode(torch.zeros(7,4).t(),cache)
        with self.assertRaisesRegex(ValueError,'inference-only'):paged_decode(q.requires_grad_(),cache)
        with self.assertRaises(TypeError):pack_kv(torch.zeros(2,17,7,dtype=torch.float16),torch.zeros(2,17,7))
        with self.assertRaises(ValueError):pack_kv(torch.zeros(2,17,7),torch.zeros(2,16,7))
        with self.assertRaisesRegex(ValueError,'inference-only'):pack_kv(torch.zeros(2,17,7,requires_grad=True),torch.zeros(2,17,7))
        with self.assertRaisesRegex(ValueError,'divisible'):paged_decode(torch.zeros(3,7),cache)
        self.assertEqual([selected_splits(n) for n in (1,2,32,33,8192)],[1,4,4,8,8])
        for split in (0,3,16,True,'all'):
            with self.assertRaises(ValueError):selected_splits(17,split)

if __name__=='__main__':unittest.main()
