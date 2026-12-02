#include "elementwise.h"

extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, uint64_t count)
{
    nd::Elementwise<nd::Op::InplaceRsqrt> kernel;
    kernel.Run(self, nullptr, self, count);
}
