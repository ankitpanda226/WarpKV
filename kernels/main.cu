#include "gpu.cuh"
#include <math_constants.h>
#include "reference.hpp"
__device__ float warp_sum(float x){for(int delta=16;delta;delta/=2)x+=__shfl_down_sync(0xffffffff,x,delta);return __shfl_sync(0xffffffff,x,0);}
// One warp per (head, split). Each lane owns up to eight output dimensions.
// No scores/probabilities are materialized; softmax is updated online.
__global__ void decode(const float* q,const float* k,const float* v,const int* table,float* partial,
                       int tokens,int dim,int pages,int splits){
    int head=blockIdx.x,split=blockIdx.y,lane=threadIdx.x;
    float accum[8]={0},maximum=-CUDART_INF_F,denom=0;
    int begin=(tokens*split)/splits,end=(tokens*(split+1))/splits;
    for(int token=begin;token<end;++token){
        std::size_t off=(std::size_t(table[head*pages+token/16])*16+token%16)*dim;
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
int main(int argc,char** argv){try{
    require(argc==1||argc==4,"usage: warpkv [HEADS TOKENS DIM]");
    int h=argc==4?positive(argv[1],32):8,t=argc==4?positive(argv[2],8192):513,d=argc==4?positive(argv[3],256):64;
    print_device();Cache cache(h,t,d);auto q=random_values(std::size_t(h)*d,3);auto ref=attention_reference(q,cache);
    DeviceBuffer<float> dq(q.size()),dk(cache.k.size()),dv(cache.v.size()),out(q.size());DeviceBuffer<int> table(cache.table.size());
    dq.upload(q);dk.upload(cache.k);dv.upload(cache.v);table.upload(cache.table);Events timer;
    std::cout<<"kernel,heads,tokens,dim,splits,ms,max_abs_error\n";
    // Both unsplit and split executions are checked against an independent dense reference.
    for(int splits: {1,2,4,8}){
        DeviceBuffer<float> partial(std::size_t(h)*splits*(d+2));
        auto launch=[&]{decode<<<dim3(h,splits),32>>>(dq.data,dk.data,dv.data,table.data,partial.data,t,d,cache.pages,splits);
                       finish<<<h,32>>>(partial.data,out.data,d,splits);};
        launch();CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());float error=compare(out.download(),ref,2e-5f,2e-3f);
        float ms=timer.measure(launch);std::cout<<"paged_decode,"<<h<<","<<t<<","<<d<<","<<splits<<","<<ms<<","<<error<<"\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
