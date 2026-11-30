"""Eager FP32-accumulation inference adapter; build the CUDA bridge before CUDA execution."""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import torch

@dataclass
class _PagedKV:
    _k: torch.Tensor
    _v: torch.Tensor
    _table: torch.Tensor
    tokens: int
    kv_heads: int
    dim: int
    capacity: int
    _start: int = 0

    @property
    def kv_bytes(self):return (self._k.numel()+self._v.numel())*self._k.element_size()

@dataclass(frozen=True)
class _Workspace:
    output: torch.Tensor
    _partial: torch.Tensor
    splits: int

def selected_splits(tokens,splits='auto'):
    if type(tokens) is not int or not 1<=tokens<=8192:raise ValueError('tokens outside [1,8192]')
    if splits=='auto':return 1 if tokens==1 else 4 if tokens<=32 else 8
    if type(splits) is not int or splits not in (1,2,4,8):raise ValueError('splits must be auto or 1,2,4,8')
    return splits

@torch.no_grad()
def pack_kv(key,value,device=None,capacity=None):
    """Pack dense [KV heads,tokens,dim] tensors once, outside decode timing.

    The private page table is generated in bounds and must not be modified.
    CPU packing is supported for layout tests; decode itself requires CUDA.
    """
    if key.ndim!=3 or tuple(value.shape)!=tuple(key.shape):raise ValueError('expected equal [KV heads,tokens,dim] shapes')
    if key.dtype not in (torch.float32,torch.float16) or value.dtype!=key.dtype:raise TypeError('K/V must have matching FP32 or FP16 dtype')
    if key.requires_grad or value.requires_grad:raise ValueError('WarpKV adapter is inference-only')
    kv,tokens,dim=map(int,key.shape)
    if not 1<=kv<=32 or not 1<=tokens<=8192 or not 1<=dim<=256:raise ValueError('cache shape outside supported limits')
    capacity=tokens if capacity is None else capacity
    if type(capacity) is not int or not tokens<=capacity<=8192:raise ValueError("capacity must be an integer between tokens and 8192")
    target=key.device if device is None else torch.device(device);pages=(capacity+15)//16;total=kv*pages
    table=torch.arange(total-1,-1,-1,dtype=torch.int64,device=target).reshape(kv,pages)
    def pack(x):
        padded=torch.zeros((kv,pages*16,dim),dtype=key.dtype,device=target)
        padded[:,:tokens,:].copy_(x.to(target))
        physical=torch.empty((total,16,dim),dtype=key.dtype,device=target)
        physical.index_copy_(0,table.flatten(),padded.reshape(total,16,dim))
        return physical
    return _PagedKV(pack(key),pack(value),table.to(torch.int32).contiguous(),tokens,kv,dim,capacity)

@torch.no_grad()
def empty_kv_cache(kv_heads,dim,capacity,device="cpu",dtype=torch.float32):
    """Allocate fixed storage for a single append-only sequence, initially empty."""
    for name,n,limit in (("kv_heads",kv_heads,32),("dim",dim,256),("capacity",capacity,8192)):
        if type(n) is not int or not 1<=n<=limit:raise ValueError(name+" outside supported limits")
    if dtype not in (torch.float32,torch.float16):raise TypeError("cache dtype must be FP32 or FP16")
    pages=(capacity+15)//16;total=kv_heads*pages
    table=torch.arange(total-1,-1,-1,dtype=torch.int32,device=device).reshape(kv_heads,pages)
    k=torch.zeros((total,16,dim),dtype=dtype,device=device)
    return _PagedKV(k,torch.zeros_like(k),table,0,kv_heads,dim,capacity)

@torch.no_grad()
def append_kv_(cache,key,value,backend='torch'):
    """Append [KV heads,new tokens,dim] in place; return the same cache.

    backend='torch' preserves the validated indexing implementation. Explicit
    backend='cuda' uses one fused K/V copy kernel and requires the ABI 4 bridge.
    Storage/table pointers stay fixed. Calls and decode must be serialized;
    cross-stream dependencies are the caller's responsibility. Metadata advances
    after enqueue, without a device synchronization. This is not a branching cache.
    """
    if not isinstance(cache,_PagedKV):raise TypeError("cache must come from a WarpKV factory")
    if key.ndim!=3 or tuple(value.shape)!=tuple(key.shape) or key.shape[0]!=cache.kv_heads or key.shape[2]!=cache.dim:
        raise ValueError("expected matching [KV heads,new tokens,dim] shapes")
    if key.dtype!=cache._k.dtype or value.dtype!=cache._k.dtype:raise TypeError("append dtype must match cache")
    if key.requires_grad or value.requires_grad:raise ValueError("WarpKV adapter is inference-only")
    if key.device!=cache._k.device or value.device!=cache._k.device:raise ValueError("append tensors and cache must be on the same device")
    count=key.shape[1]
    if count<1 or cache.tokens+count>cache.capacity:raise ValueError("append exceeds capacity or is empty")
    if backend not in ('torch','cuda'):raise ValueError("append backend must be torch or cuda")
    if backend=='cuda' and key.device.type!='cuda':raise ValueError("CUDA append requires CUDA tensors")
    # Validate every contract before touching storage; select only new token rows.
    if backend=='cuda':
        lib=_library();error=ctypes.create_string_buffer(1024)
        with torch.cuda.device(key.device):
            stream=torch.cuda.current_stream(key.device)
            tensors=(key,value,cache._k,cache._v,cache._table)
            typed=cache._start!=0 or key.dtype==torch.float16
            function=lib.warpkv_append_typed_cuda if typed else lib.warpkv_append_cuda
            kind=[int(key.dtype==torch.float16)] if typed else []
            status=function(*[ctypes.c_void_p(t.data_ptr()) for t in tensors],
                cache.kv_heads,(cache._start+cache.tokens)%cache.capacity,count,cache.dim,cache._table.shape[1],cache.capacity,
                key.device.index,*kind,*key.stride(),*value.stride(),
                ctypes.c_void_p(stream.cuda_stream),error,len(error))
            if status:raise RuntimeError('WarpKV CUDA append: '+error.value.decode(errors='replace'))
    else:
        positions=(torch.arange(cache.tokens,cache.tokens+count,device=key.device)+cache._start)%cache.capacity
        rows=(cache._table[:,positions//16].long()*16+positions%16).flatten()
        cache._k.view(-1,cache.dim).index_copy_(0,rows,key.reshape(-1,cache.dim))
        cache._v.view(-1,cache.dim).index_copy_(0,rows,value.reshape(-1,cache.dim))
    if key.device.type=="cuda":
        stream=torch.cuda.current_stream(key.device)
        for tensor in (key,value,cache._k,cache._v,cache._table):tensor.record_stream(stream)
    cache.tokens+=count
    return cache

def evict_kv_(cache,tokens):
    """Drop a logical prefix without moving data; caller serializes cache uses."""
    if not isinstance(cache,_PagedKV):raise TypeError('cache must come from a WarpKV factory')
    if type(tokens) is not int or not 1<=tokens<=cache.tokens:raise ValueError('eviction count must be in [1,active tokens]')
    cache._start=(cache._start+tokens)%cache.capacity;cache.tokens-=tokens
    return cache

def unpack_kv(cache):
    """Materialize the logical ring prefix; outside prepared-call timing."""
    positions=(torch.arange(cache.tokens,device=cache._k.device)+cache._start)%cache.capacity
    rows=(cache._table[:,positions//16].long()*16+positions%16).flatten()
    def unpack(x):return x.view(-1,cache.dim).index_select(0,rows).reshape(cache.kv_heads,cache.tokens,cache.dim)
    return unpack(cache._k),unpack(cache._v)

def _validate(q,cache):
    if not isinstance(cache,_PagedKV):raise TypeError('cache must come from a WarpKV factory')
    if cache.tokens==0:raise ValueError('cannot decode an empty cache')
    if q.ndim!=2 or q.shape[1]!=cache.dim or not 1<=q.shape[0]<=32:raise ValueError('expected supported [query heads,dim] shape')
    if q.shape[0]<cache.kv_heads or q.shape[0]%cache.kv_heads:raise ValueError('query heads must be divisible by KV heads')
    if q.dtype not in (torch.float32,torch.float16):raise TypeError('queries must be FP32 or FP16')
    if not q.is_contiguous():raise ValueError('query must be contiguous')
    if q.requires_grad:raise ValueError('WarpKV adapter is inference-only')
    if q.device!=cache._k.device:raise ValueError('query and cache must be on the same device')
    if q.device.type!='cuda':raise ValueError('WarpKV decode requires CUDA tensors')

def make_workspace(q,cache,splits='auto'):
    _validate(q,cache);split=selected_splits(cache.tokens,splits)
    return _Workspace(torch.empty(q.shape,device=q.device,dtype=torch.float32),torch.empty(q.shape[0]*split*(cache.dim+2),device=q.device,dtype=torch.float32),split)

@lru_cache(maxsize=1)
def _library():
    path=os.environ.get('WARPKV_LIBRARY',str(Path(__file__).resolve().parents[1]/'build-torch/libwarpkv_cuda.so'))
    lib=ctypes.CDLL(str(Path(path).resolve()));lib.warpkv_cuda_abi_version.argtypes=[];lib.warpkv_cuda_abi_version.restype=ctypes.c_int
    if lib.warpkv_cuda_abi_version()!=4:raise RuntimeError('unsupported WarpKV CUDA bridge ABI')
    lib.warpkv_decode_cuda.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*7+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
    lib.warpkv_decode_cuda.restype=ctypes.c_int
    lib.warpkv_append_cuda.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*7+[ctypes.c_longlong]*6+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
    lib.warpkv_append_cuda.restype=ctypes.c_int
    lib.warpkv_decode_typed_cuda.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*11+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
    lib.warpkv_decode_typed_cuda.restype=ctypes.c_int
    lib.warpkv_append_typed_cuda.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*8+[ctypes.c_longlong]*6+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
    lib.warpkv_append_typed_cuda.restype=ctypes.c_int
    lib.warpkv_batch_cuda.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*6+[ctypes.c_void_p,ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
    lib.warpkv_batch_cuda.restype=ctypes.c_int
    return lib

def paged_decode(q,cache,splits='auto',workspace=None):
    """Return [query heads,dim] on PyTorch's current stream.

    Optional workspace reuse overwrites its previous output and requires the
    caller to serialize concurrent uses. Stream data dependencies follow normal
    PyTorch rules. No autograd, torch.compile or CUDA Graph support is promised.
    """
    _validate(q,cache);split=selected_splits(cache.tokens,splits)
    if workspace is None:workspace=make_workspace(q,cache,split)
    if not isinstance(workspace,_Workspace):raise TypeError('workspace must come from make_workspace')
    output,partial=workspace.output,workspace._partial
    valid_output=(tuple(output.shape)==tuple(q.shape) and output.device==q.device and
                  output.dtype==torch.float32 and output.is_contiguous())
    valid_scratch=(partial.device==q.device and partial.dtype==torch.float32 and
                   partial.is_contiguous() and partial.numel()==q.shape[0]*split*(cache.dim+2))
    if workspace.splits!=split or not valid_output or not valid_scratch:
        raise ValueError('workspace shape/device/split mismatch')
    lib=_library();error=ctypes.create_string_buffer(1024)
    with torch.cuda.device(q.device):
        stream=torch.cuda.current_stream(q.device)
        tensors=(q,cache._k,cache._v,cache._table,workspace._partial,workspace.output)
        typed=cache._start!=0 or q.dtype==torch.float16 or cache._k.dtype==torch.float16
        function=lib.warpkv_decode_typed_cuda if typed else lib.warpkv_decode_cuda
        kinds=[int(q.dtype==torch.float16),int(cache._k.dtype==torch.float16),cache._start,cache.capacity] if typed else []
        status=function(*[ctypes.c_void_p(t.data_ptr()) for t in tensors],
            q.shape[0],cache.kv_heads,cache.tokens,cache.dim,cache._table.shape[1],split,q.device.index,*kinds,
            ctypes.c_void_p(stream.cuda_stream),error,len(error))
        if status:raise RuntimeError('WarpKV CUDA launch: '+error.value.decode(errors='replace'))
        for tensor in tensors:tensor.record_stream(stream)
    return workspace.output

def batch_paged_decode(queries,caches):
    """Variable-length batch [B,H,D] -> FP32 output, one partition per sequence.

    All caches share dtype/device/dimension; token lengths and KV head counts may
    differ. Metadata preparation/transfer is part of this eager API call.
    """
    if queries.ndim!=3 or not 1<=queries.shape[0]<=32 or len(caches)!=queries.shape[0]:raise ValueError('expected batch [B,H,D] and one cache per sequence')
    if not queries.is_contiguous():raise ValueError('queries must be contiguous')
    for index,cache in enumerate(caches):_validate(queries[index],cache)
    if any(cache._k.dtype!=caches[0]._k.dtype for cache in caches):raise TypeError('batch cache dtypes must match')
    rows=[[c._k.data_ptr(),c._v.data_ptr(),c._table.data_ptr(),c.kv_heads,c.tokens,c._table.shape[1],c._start,c.capacity] for c in caches]
    with torch.cuda.device(queries.device):
        metadata=torch.tensor(rows,dtype=torch.int64,device=queries.device)
        output=torch.empty(queries.shape,device=queries.device,dtype=torch.float32)
        lib=_library();error=ctypes.create_string_buffer(1024);stream=torch.cuda.current_stream(queries.device)
        status=lib.warpkv_batch_cuda(ctypes.c_void_p(queries.data_ptr()),ctypes.c_void_p(metadata.data_ptr()),ctypes.c_void_p(output.data_ptr()),
            *queries.shape,int(queries.dtype==torch.float16),int(caches[0]._k.dtype==torch.float16),queries.device.index,
            ctypes.c_void_p(stream.cuda_stream),error,len(error))
        if status:raise RuntimeError('WarpKV CUDA batch: '+error.value.decode(errors='replace'))
        for tensor in [queries,metadata,output]+[t for c in caches for t in (c._k,c._v,c._table)]:tensor.record_stream(stream)
    return output

def dense_reference(query,key,value):
    """Independent CPU FP64 dense attention; cast once to FP32 output."""
    if query.device.type!='cpu' or key.device.type!='cpu' or value.device.type!='cpu':raise ValueError('reference expects CPU tensors')
    group=query.shape[0]//key.shape[0]
    if group<1 or query.shape[0]%key.shape[0]:raise ValueError('invalid query/KV ratio')
    k=key.double().repeat_interleave(group,dim=0);v=value.double().repeat_interleave(group,dim=0)
    scores=torch.einsum('hd,htd->ht',query.double(),k)/math.sqrt(query.shape[1])
    return torch.einsum('ht,htd->hd',scores.softmax(-1),v).float()

def sdpa_math(query,key,value):
    """Prepared dense FP32 math SDPA; no causal mask, dropout or page gather."""
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from torch.nn.functional import scaled_dot_product_attention
    with sdpa_kernel([SDPBackend.MATH]):
        return scaled_dot_product_attention(query[None,:,None,:],key[None],value[None],
            dropout_p=0.0,is_causal=False,enable_gqa=query.shape[0]!=key.shape[0])[0,:,0,:]
