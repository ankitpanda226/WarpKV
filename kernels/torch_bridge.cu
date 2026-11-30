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
extern "C" int warpkv_cuda_abi_version(){return 3;}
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
            key,value,k,v,table,start,dim,pages,kh,kt,kd,vh,vt,vd);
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
        warpkv_cuda::decode<<<dim3(heads,splits),32,0,stream>>>(q,k,v,table,partial,tokens,dim,pages,splits,heads/kv_heads);
        checked(cudaGetLastError());
        warpkv_cuda::finish<<<heads,32,0,stream>>>(partial,out,dim,splits);checked(cudaGetLastError());
        return 0; // Asynchronous: PyTorch/caller determines synchronization.
    }catch(const std::exception& e){if(error&&capacity)std::snprintf(error,capacity,"%s",e.what());return 1;}
    catch(...){if(error&&capacity)std::snprintf(error,capacity,"unknown WarpKV launch failure");return 1;}
}
