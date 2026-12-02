#include "elementwise.h"

extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR out, uint64_t count)
{
    nd::Elementwise<nd::Op::Relu> kernel;
    kernel.Run(x, nullptr, out, count);
}
