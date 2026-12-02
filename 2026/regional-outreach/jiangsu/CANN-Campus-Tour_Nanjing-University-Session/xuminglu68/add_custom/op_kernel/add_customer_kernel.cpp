#include "kernel_operator.h"

namespace AscendC {
template<typename T>
__global__ void AddCustomerKernel(__gm__ T* x1, __gm__ T* x2, __gm__ T* out, uint32_t dataNum)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < dataNum)
    {
        out[idx] = x1[idx] + x2[idx];
    }
}
}