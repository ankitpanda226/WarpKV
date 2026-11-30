// Torch-independent C ABI: tensors and allocation remain owned by Python/PyTorch.
#include "attention_kernels.cuh"
#include "append_kv.cuh"
#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
void checked(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
struct DeviceGuard {
    int previous;
    explicit DeviceGuard(int device){checked(cudaGetDevice(&previous));checked(cudaSetDevice(device));}
    ~DeviceGuard(){cudaSetDevice(previous);}
};
}
extern "C" int warpkv_cuda_abi_version(){return 4;}
extern "C" int warpkv_append_cuda(const float* key,const float* value,float* k,float* v,
    const int* table,int kv_heads,int start,int count,int dim,int pages,int tokens_capacity,
    int device,long long kh,long long kt,long long kd,long long vh,long long vt,long long vd,
    void* stream_handle,char* error,std::size_t capacity) noexcept {
    try {
        if(!key||!value||!k||!v||!table||kv_heads<1||kv_heads>32||dim<1||dim>256||
           tokens_capacity<1||tokens_capacity>8192||pages!=(tokens_capacity+15)/16||
           start<0||start>tokens_capacity||count<1||count>tokens_capacity-start||
           kh<0||kt<0||kd<0||vh<0||vt<0||vd<0)
            throw std::runtime_error("invalid WarpKV append ABI arguments");
        DeviceGuard guard(device);auto stream=reinterpret_cast<cudaStream_t>(stream_handle);
        warpkv_cuda::append_kv<<<dim3(count,kv_heads),128,0,stream>>>(
            key,value,k,v,table,start,dim,pages,tokens_capacity,kh,kt,kd,vh,vt,vd);
        checked(cudaGetLastError());
        return 0;
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
    catch(...){if(error&&capacity)std::snprintf(error,capacity,"unknown WarpKV append failure");return 1;}
}
extern "C" int warpkv_decode_cuda(const float* q,const float* k,const float* v,const int* table,
    float* partial,float* out,int heads,int kv_heads,int tokens,int dim,int pages,int splits,
    int device,void* stream_handle,char* error,std::size_t capacity) noexcept {
    try {
        if(!q||!k||!v||!table||!partial||!out||heads<1||heads>32||kv_heads<1||kv_heads>heads||heads%kv_heads||
           tokens<1||tokens>8192||dim<1||dim>256||pages<(tokens+15)/16||pages>512||
           (splits!=1&&splits!=2&&splits!=4&&splits!=8))throw std::runtime_error("invalid WarpKV ABI arguments");
        DeviceGuard guard(device);auto stream=reinterpret_cast<cudaStream_t>(stream_handle);
        warpkv_cuda::decode<<<dim3(heads,splits),32,0,stream>>>(q,k,v,table,partial,tokens,dim,pages,splits,heads/kv_heads,0,tokens);
        checked(cudaGetLastError());
        warpkv_cuda::finish<<<heads,32,0,stream>>>(partial,out,dim,splits);checked(cudaGetLastError());
        return 0; // Asynchronous: PyTorch/caller determines synchronization.
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
    catch(...){if(error&&capacity)std::snprintf(error,capacity,"unknown WarpKV launch failure");return 1;}
}

namespace {
template<class Q,class KV> void typed_decode(const void* q,const void* k,const void* v,const int* table,
    float* partial,float* out,int heads,int kv_heads,int tokens,int dim,int pages,int splits,
    int start,int capacity,cudaStream_t stream){
    warpkv_cuda::decode<<<dim3(heads,splits),32,0,stream>>>(static_cast<const Q*>(q),static_cast<const KV*>(k),static_cast<const KV*>(v),
        table,partial,tokens,dim,pages,splits,heads/kv_heads,start,capacity);checked(cudaGetLastError());
    warpkv_cuda::finish<<<heads,32,0,stream>>>(partial,out,dim,splits);checked(cudaGetLastError());
}
template<class Q,class KV> void typed_batch(const void* q,const std::int64_t* metadata,float* out,
    int batch,int heads,int dim,cudaStream_t stream){
    warpkv_cuda::batch_decode<Q,KV><<<dim3(heads,batch),32,0,stream>>>(static_cast<const Q*>(q),metadata,out,heads,dim);
    checked(cudaGetLastError());
}
}
extern "C" int warpkv_decode_typed_cuda(const void* q,const void* k,const void* v,const int* table,
    float* partial,float* out,int heads,int kv_heads,int tokens,int dim,int pages,int splits,
    int device,int qtype,int kvtype,int start,int tokens_capacity,void* stream_handle,char* error,std::size_t capacity) noexcept {
    try{
        if(!q||!k||!v||!table||!partial||!out||heads<1||heads>32||kv_heads<1||kv_heads>heads||heads%kv_heads||
            tokens<1||tokens>tokens_capacity||tokens_capacity>8192||dim<1||dim>256||pages!=(tokens_capacity+15)/16||
            start<0||start>=tokens_capacity||qtype<0||qtype>1||kvtype<0||kvtype>1||
            (splits!=1&&splits!=2&&splits!=4&&splits!=8))throw std::runtime_error("invalid WarpKV typed decode arguments");
        DeviceGuard guard(device);auto stream=reinterpret_cast<cudaStream_t>(stream_handle);
        if(qtype==0&&kvtype==0)typed_decode<float,float>(q,k,v,table,partial,out,heads,kv_heads,tokens,dim,pages,splits,start,tokens_capacity,stream);
        else if(qtype==1&&kvtype==0)typed_decode<__half,float>(q,k,v,table,partial,out,heads,kv_heads,tokens,dim,pages,splits,start,tokens_capacity,stream);
        else if(qtype==0&&kvtype==1)typed_decode<float,__half>(q,k,v,table,partial,out,heads,kv_heads,tokens,dim,pages,splits,start,tokens_capacity,stream);
        else typed_decode<__half,__half>(q,k,v,table,partial,out,heads,kv_heads,tokens,dim,pages,splits,start,tokens_capacity,stream);
        return 0;
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
}
extern "C" int warpkv_append_typed_cuda(const void* key,const void* value,void* k,void* v,
    const int* table,int kv_heads,int start,int count,int dim,int pages,int tokens_capacity,int device,int dtype,
    long long kh,long long kt,long long kd,long long vh,long long vt,long long vd,void* stream_handle,char* error,std::size_t capacity) noexcept {
    try{
        if(!key||!value||!k||!v||!table||kv_heads<1||kv_heads>32||dim<1||dim>256||tokens_capacity<1||tokens_capacity>8192||
            pages!=(tokens_capacity+15)/16||start<0||start>=tokens_capacity||count<1||count>tokens_capacity||dtype<0||dtype>1||
            kh<0||kt<0||kd<0||vh<0||vt<0||vd<0)throw std::runtime_error("invalid WarpKV typed append arguments");
        DeviceGuard guard(device);auto stream=reinterpret_cast<cudaStream_t>(stream_handle);
        if(dtype==0)warpkv_cuda::append_kv<<<dim3(count,kv_heads),128,0,stream>>>(static_cast<const float*>(key),static_cast<const float*>(value),
            static_cast<float*>(k),static_cast<float*>(v),table,start,dim,pages,tokens_capacity,kh,kt,kd,vh,vt,vd);
        else warpkv_cuda::append_kv<<<dim3(count,kv_heads),128,0,stream>>>(static_cast<const __half*>(key),static_cast<const __half*>(value),
            static_cast<__half*>(k),static_cast<__half*>(v),table,start,dim,pages,tokens_capacity,kh,kt,kd,vh,vt,vd);
        checked(cudaGetLastError());return 0;
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
}
extern "C" int warpkv_batch_cuda(const void* q,const std::int64_t* metadata,float* out,int batch,int heads,int dim,
    int qtype,int kvtype,int device,void* stream_handle,char* error,std::size_t capacity) noexcept {
    try{
        if(!q||!metadata||!out||batch<1||batch>32||heads<1||heads>32||dim<1||dim>256||qtype<0||qtype>1||kvtype<0||kvtype>1)
            throw std::runtime_error("invalid WarpKV batch arguments");
        DeviceGuard guard(device);auto stream=reinterpret_cast<cudaStream_t>(stream_handle);
        if(qtype==0&&kvtype==0)typed_batch<float,float>(q,metadata,out,batch,heads,dim,stream);
        else if(qtype==1&&kvtype==0)typed_batch<__half,float>(q,metadata,out,batch,heads,dim,stream);
        else if(qtype==0&&kvtype==1)typed_batch<float,__half>(q,metadata,out,batch,heads,dim,stream);
        else typed_batch<__half,__half>(q,metadata,out,batch,heads,dim,stream);
        return 0;
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
}
