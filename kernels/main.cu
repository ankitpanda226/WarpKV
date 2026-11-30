#include "gpu.cuh"
#include <math_constants.h>
#include "reference.hpp"
#include "benchmark_options.hpp"
#include <iomanip>
#include "attention_kernels.cuh"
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
        auto launch=[&]{warpkv_cuda::decode<<<dim3(h,splits),32>>>(dq.data,dk.data,dv.data,table.data,partial.data,t,d,cache.pages,splits,h/options.kv_heads,0,t);
                       warpkv_cuda::finish<<<h,32>>>(partial.data,out.data,d,splits);};
        CUDA(cudaMemset(out.data,0xff,out.size*sizeof(float)));
        CUDA(cudaMemset(partial.data,0xff,partial.size*sizeof(float)));
        launch();CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());float error=compare(out.download(),ref,2e-5f,2e-3f);
        float ms=timer.measure(launch,options.iterations);std::cout<<"paged_decode,"<<h<<","<<options.kv_heads<<","<<t<<","<<d<<","<<splits<<","<<ms<<","<<error<<","<<partial.size*sizeof(float)<<","<<(cache.k.size()+cache.v.size())*sizeof(float)<<"\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
