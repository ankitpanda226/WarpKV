"""Real CPU Torch checks for packing, independent references and API contracts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import pack_kv,unpack_kv,dense_reference,paged_decode,selected_splits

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
