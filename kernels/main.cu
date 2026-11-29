#include "gpu.cuh"
#include <math_constants.h>
#include "reference.hpp"
#include "benchmark_options.hpp"
#include <iomanip>
__device__ float warp_sum(float x){for(int delta=16;delta;delta/=2)x+=__shfl_down_sync(0xffffffff,x,delta);return __shfl_sync(0xffffffff,x,0);}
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
int main(int argc,char** argv){try{
    const auto options=parse_options(std::vector<std::string>(argv+1,argv+argc));
    const int selected=requested_splits(options);
    if(options.splits=="auto")std::cerr<<"split_policy=tokens-v1 selected_splits="<<selected<<"\n";
    int h=options.heads,t=options.tokens,d=options.dim;
    print_device();Cache cache(options.kv_heads,t,d,options.seed+8);auto q=random_values(std::size_t(h)*d,options.seed);auto ref=attention_reference(q,cache);
    std::cerr<<"seed="<<options.seed<<" iterations="<<options.iterations<<" order="<<options.order<<" kv_heads="<<options.kv_heads<<"\n";
    DeviceBuffer<float> dq(q.size()),dk(cache.k.size()),dv(cache.v.size()),out(q.size());DeviceBuffer<int> table(cache.table.size());
    dq.upload(q);dk.upload(cache.k);dv.upload(cache.v);table.upload(cache.table);Events timer;
    std::cout<<std::setprecision(9)<<"kernel,heads,kv_heads,tokens,dim,splits,ms,max_abs_error,scratch_bytes,kv_cache_bytes\n";
    // Both unsplit and split executions are checked against an independent dense reference.
    const int choices[]={1,2,4,8};
    for(int position=0;position<4;++position){
        int splits=choices[(position+options.order-1)%4];
        if(selected && splits!=selected)continue;
        DeviceBuffer<float> partial(std::size_t(h)*splits*(d+2));
        auto launch=[&]{decode<<<dim3(h,splits),32>>>(dq.data,dk.data,dv.data,table.data,partial.data,t,d,cache.pages,splits,h/options.kv_heads);
                       finish<<<h,32>>>(partial.data,out.data,d,splits);};
        CUDA(cudaMemset(out.data,0xff,out.size*sizeof(float)));
        CUDA(cudaMemset(partial.data,0xff,partial.size*sizeof(float)));
        launch();CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());float error=compare(out.download(),ref,2e-5f,2e-3f);
        float ms=timer.measure(launch,options.iterations);std::cout<<"paged_decode,"<<h<<","<<options.kv_heads<<","<<t<<","<<d<<","<<splits<<","<<ms<<","<<error<<","<<partial.size*sizeof(float)<<","<<(cache.k.size()+cache.v.size())*sizeof(float)<<"\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
