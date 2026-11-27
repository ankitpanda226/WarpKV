#pragma once
#include "common.hpp"
#include <cuda_runtime.h>
inline void cuda_check(cudaError_t code, const char* expr, const char* file, int line) {
    if(code!=cudaSuccess) throw std::runtime_error(std::string(file)+":"+std::to_string(line)+
        " "+expr+": "+cudaGetErrorString(code));
}
#define CUDA(expr) cuda_check((expr),#expr,__FILE__,__LINE__)
template<class T> struct DeviceBuffer {
    T* data=nullptr; std::size_t size;
    explicit DeviceBuffer(std::size_t n):size(n) { CUDA(cudaMalloc(reinterpret_cast<void**>(&data),n*sizeof(T))); }
    ~DeviceBuffer() { if(data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&)=delete; DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    void upload(const std::vector<T>& x) { require(x.size()==size,"upload size"); CUDA(cudaMemcpy(data,x.data(),size*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> download() const { std::vector<T> x(size); CUDA(cudaMemcpy(x.data(),data,size*sizeof(T),cudaMemcpyDeviceToHost)); return x; }
};
struct Events {
    cudaEvent_t a{},b{};
    Events(){ CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b)); }
    ~Events(){ cudaEventDestroy(a); cudaEventDestroy(b); }
    template<class F> float measure(F launch, int iterations=20) {
        for(int i=0;i<3;++i) launch(); CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
        CUDA(cudaEventRecord(a)); for(int i=0;i<iterations;++i) launch();
        CUDA(cudaGetLastError()); CUDA(cudaEventRecord(b)); CUDA(cudaEventSynchronize(b));
        float ms=0; CUDA(cudaEventElapsedTime(&ms,a,b)); return ms/iterations;
    }
};
inline void print_device(){ int dev=0; CUDA(cudaGetDevice(&dev)); cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p,dev));
    std::cerr<<"device="<<p.name<<" compute="<<p.major<<"."<<p.minor<<"\n"; }
