#pragma once
#include <cuda_runtime.h>

namespace warpkv_cuda {
// One block per incoming KV-head/token row. Both sources can be strided views.
// The factory owns a valid, nonaliasing physical page table.
__global__ void append_kv(const float* key,const float* value,float* k,float* v,
    const int* table,int start,int dim,int pages,
    long long kh,long long kt,long long kd,long long vh,long long vt,long long vd) {
    const int token=blockIdx.x,head=blockIdx.y,logical=start+token;
    const int row=table[head*pages+logical/16]*16+logical%16;
    for(int d=threadIdx.x;d<dim;d+=blockDim.x){
        k[row*dim+d]=key[head*kh+token*kt+d*kd];
        v[row*dim+d]=value[head*vh+token*vt+d*vd];
    }
}
}
