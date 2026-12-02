#include "elementwise.h"

extern "C" __global__ __aicore__ void atanh_custom(GM_ADDR x, GM_ADDR out, uint64_t count)
{
    nd::Elementwise<nd::Op::Atanh> kernel;
    kernel.Run(x, nullptr, out, count);
}
