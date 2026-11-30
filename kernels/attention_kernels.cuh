#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstddef>
namespace warpkv_cuda {
__device__ inline float warp_sum(float x){for(int delta=16;delta;delta/=2)x+=__shfl_down_sync(0xffffffff,x,delta);return __shfl_sync(0xffffffff,x,0);}
// One warp per (head, split). Each lane owns up to eight output dimensions.
// No scores/probabilities are materialized; softmax is updated online.
__global__ void decode(const float* q,const float* k,const float* v,const int* table,float* partial,
                       int tokens,int dim,int pages,int splits,int queries_per_kv){
    int head=blockIdx.x,split=blockIdx.y,lane=threadIdx.x;
    int kv_head=head/queries_per_kv;
    float accum[8]={0},maximum=-CUDART_INF_F,denom=0;
    int begin=(tokens*split)/splits,end=(tokens*(split+1))/splits;
    for(int token=begin;token<end;++token){
        std::size_t off=(std::size_t(table[kv_head*pages+token/16])*16+token%16)*dim;
        float score=0;for(int d=lane;d<dim;d+=32)score=fmaf(q[head*dim+d],k[off+d],score);
        score=warp_sum(score)*rsqrtf(float(dim));
        float next=fmaxf(maximum,score),alpha=expf(maximum-next),beta=expf(score-next);
        for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)accum[slot]=accum[slot]*alpha+v[off+d]*beta;}
        denom=denom*alpha+beta;maximum=next;
    }
    std::size_t base=(std::size_t(head)*splits+split)*(dim+2);
    if(lane==0){partial[base]=maximum;partial[base+1]=denom;}
    for(int slot=0;slot<8;++slot){int d=lane+slot*32;if(d<dim)partial[base+2+d]=accum[slot];}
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
