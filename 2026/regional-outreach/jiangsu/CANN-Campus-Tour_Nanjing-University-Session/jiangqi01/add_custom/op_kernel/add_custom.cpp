/**
 * add_custom 算子 Kernel 侧实现 + 核函数入口
 */
#include "add_custom.h"

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 uint32_t blockLength, uint32_t tileNum,
                                                 uint32_t tileLength) {
    KernelAdd op;
    op.Init(x, y, z, blockLength, tileNum, tileLength);
    op.Process();
}
