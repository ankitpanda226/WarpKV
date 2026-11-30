#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>
namespace warpkv_cuda {
__device__ inline float warp_sum(float x){for(int delta=16;delta;delta/=2)x+=__shfl_down_sync(0xffffffff,x,delta);return __shfl_sync(0xffffffff,x,0);}
// All attention arithmetic and output remain FP32, including FP16 storage/input.
template<class Q,class KV>
__device__ void accumulate(const Q* q,const KV* k,const KV* v,const int* table,
    int head,int kv_head,int begin,int end,int dim,int pages,int start,int capacity,
    float (&accum)[8],float& maximum,float& denom){
    int lane=threadIdx.x;
    for(int token=begin;token<end;++token){
        int logical=start+token;if(logical>=capacity)logical-=capacity;
        std::size_t off=(std::size_t(table[kv_head*pages+logical/16])*16+logical%16)*dim;
        float score=0;for(int d=lane;d<dim;d+=32)score=fmaf(float(q[head*dim+d]),float(k[off+d]),score);
        score=warp_sum(score)*rsqrtf(float(dim));
        float next=fmaxf(maximum,score),alpha=expf(maximum-next),beta=expf(score-next);
        for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)accum[slot]=accum[slot]*alpha+float(v[off+d])*beta;}
        denom=denom*alpha+beta;maximum=next;
    }
}
template<class Q,class KV>
__global__ void decode(const Q* q,const KV* k,const KV* v,const int* table,float* partial,
                       int tokens,int dim,int pages,int splits,int queries_per_kv,int start,int capacity){
    int head=blockIdx.x,split=blockIdx.y,lane=threadIdx.x;
    float accum[8]={0},maximum=-CUDART_INF_F,denom=0;
    accumulate(q,k,v,table,head,head/queries_per_kv,(tokens*split)/splits,(tokens*(split+1))/splits,
        dim,pages,start,capacity,accum,maximum,denom);
    std::size_t base=(std::size_t(head)*splits+split)*(dim+2);
    if(lane==0){partial[base]=maximum;partial[base+1]=denom;}
    for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)partial[base+2+d]=accum[slot];}
}
// One native launch for a variable-length batch; one warp per sequence/head.
// Metadata rows contain K/V/table pointers, KV heads, tokens, pages, start, capacity.
// This baseline uses one partition per sequence, not adaptive Split-KV batching.
template<class Q,class KV>
__global__ void batch_decode(const Q* q,const std::int64_t* metadata,float* out,int heads,int dim){
    int batch=blockIdx.y,head=blockIdx.x,lane=threadIdx.x;const auto* m=metadata+batch*8;
    const auto* k=reinterpret_cast<const KV*>(m[0]);const auto* v=reinterpret_cast<const KV*>(m[1]);
    const auto* table=reinterpret_cast<const int*>(m[2]);
    float accum[8]={0},maximum=-CUDART_INF_F,denom=0;
    accumulate(q+std::size_t(batch)*heads*dim,k,v,table,head,head/(heads/int(m[3])),0,int(m[4]),
        dim,int(m[5]),int(m[6]),int(m[7]),accum,maximum,denom);
    for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)out[(std::size_t(batch)*heads+head)*dim+d]=accum[slot]/denom;}
}
__global__ void finish(const float* partial,float* out,int dim,int splits){
    int head=blockIdx.x,lane=threadIdx.x;float maximum=-CUDART_INF_F,denom=0,accum[8]={0};
    for(int split=0;split<splits;++split){
        std::size_t base=(std::size_t(head)*splits+split)*(dim+2);float l=partial[base+1];
        if(l==0)continue;float m=partial[base],next=fmaxf(maximum,m),a=expf(maximum-next),b=expf(m-next);
        for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)accum[slot]=accum[slot]*a+partial[base+2+d]*b;}
        denom=denom*a+l*b;maximum=next;
    }
    for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)out[head*dim+d]=accum[slot]/denom;}
}
}
