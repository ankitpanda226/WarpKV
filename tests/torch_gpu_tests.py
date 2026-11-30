"""Allocated GPU checks: matched CPU oracle/SDPA, eager and workspace paths, streams."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import torch
from warpkv_torch import pack_kv,paged_decode,make_workspace,dense_reference,sdpa_math

torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
if not torch.cuda.is_available():raise SystemExit('CUDA is required; adapter checks may not silently skip')

def check(h,kv,t,d,seed,side_stream=False):
    generator=torch.Generator().manual_seed(seed)
    qcpu=torch.rand((h,d),generator=generator,dtype=torch.float32)-.5
    kcpu=torch.rand((kv,t,d),generator=generator,dtype=torch.float32)-.5;vcpu=torch.rand((kv,t,d),generator=generator,dtype=torch.float32)-.5
    reference=dense_reference(qcpu,kcpu,vcpu)
    stream=torch.cuda.Stream() if side_stream else torch.cuda.current_stream()
    with torch.cuda.stream(stream),torch.inference_mode():
        q=qcpu.cuda();k=kcpu.cuda();v=vcpu.cuda();cache=pack_kv(k,v)
        for split in (1,2,4,8):
            workspace=make_workspace(q,cache,split);workspace.output.fill_(float('nan'));workspace._partial.fill_(float('nan'))
            got=paged_decode(q,cache,split,workspace)
            torch.testing.assert_close(got.cpu(),reference,atol=2e-5,rtol=2e-3)
        got=paged_decode(q,cache);other=paged_decode(q,cache)
        assert got.data_ptr()!=other.data_ptr()
        torch.testing.assert_close(got.cpu(),reference,atol=2e-5,rtol=2e-3)
        torch.testing.assert_close(sdpa_math(q,k,v).cpu(),reference,atol=2e-5,rtol=2e-3)
        try:paged_decode(q.half(),cache)
        except TypeError:pass
        else:raise AssertionError('half query accepted')
    stream.synchronize()
    print('Passed Torch CUDA',h,kv,t,d,'side_stream',side_stream,flush=True)

for shape in ((1,1,1,1),(8,2,17,33),(8,1,1,256),(16,4,129,64),(8,1,1024,128)):
    check(*shape,seed=901)
check(8,2,65,7,seed=903,side_stream=True)
print('Torch adapter GPU checks passed')
