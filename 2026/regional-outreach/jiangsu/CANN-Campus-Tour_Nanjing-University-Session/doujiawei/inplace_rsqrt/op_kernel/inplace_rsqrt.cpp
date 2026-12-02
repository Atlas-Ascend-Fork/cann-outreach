/**
 * InplaceRsqrt 算子 Kernel 侧实现 + 核函数入口
 *
 * 原位语义：只有一个 GM 地址 self，计算结果直接覆盖该地址。
 */
#include "inplace_rsqrt.h"

extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self,
                                                    uint32_t blockLength,
                                                    uint32_t tileNum,
                                                    uint32_t tileLength) {
    KernelInplaceRsqrt op;
    op.Init(self, blockLength, tileNum, tileLength);
    op.Process();
}
