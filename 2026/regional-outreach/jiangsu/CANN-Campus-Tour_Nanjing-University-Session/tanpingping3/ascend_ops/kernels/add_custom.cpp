#include "elementwise.h"

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint64_t count)
{
    nd::Elementwise<nd::Op::Add> kernel;
    kernel.Run(x, y, z, count);
}
