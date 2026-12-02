/**
 * @file atanh_custom.h
 * @brief atanh 自定义算子 Kernel 侧实现头文件
 */

#ifndef ATANH_CUSTOM_KERNEL_H
#define ATANH_CUSTOM_KERNEL_H

#include "kernel_operator.h"

#include "../op_host/atanh_tiling.h"
#include "../op_host/atanh_tiling_defines.h"

namespace ascendc {

/**
 * @brief 单核 atanh 计算：
 *        从 GM 加载输入到 UB，调用 AscendC 数学库 Atanh 接口逐元素计算，
 *        结果写回 GM。
 *
 * @param x 本核输入 GM 起始地址
 * @param y 本核输出 GM 起始地址
 * @param count 本核处理元素数
 * @param tmpBufferSize Atanh 计算所需临时空间大小（字节）
 */
__aicore__ inline void AtanhCompute(const __gm__ half *x, __gm__ half *y, uint32_t count,
                                    uint32_t tmpBufferSize)
{
    using namespace AscendC;

    TPipe pipe;
    TQue<TPosition::VECIN, 2> xQue;
    TQue<TPosition::VECOUT, 2> yQue;
    TQue<TPosition::VECCALC, 1> tmpQue;

    const uint32_t byteCount = count * ATANH_CUSTOM_DTYPE_SIZE;
    pipe.InitQue(xQue, 1, byteCount);
    pipe.InitQue(yQue, 1, byteCount);
    pipe.InitQue(tmpQue, 1, tmpBufferSize);

    LocalTensor<half> xLocal = xQue.AllocTensor<half>();
    LocalTensor<half> yLocal = yQue.AllocTensor<half>();
    LocalTensor<uint8_t> tmpBuf = tmpQue.AllocTensor<uint8_t>();

    // GM -> UB
    DataCopy(xLocal, x, count);
    // 逐元素 atanh 计算（src 与 dst 地址不可重叠）
    Atanh(yLocal, xLocal, tmpBuf, count);
    // UB -> GM
    DataCopy(y, yLocal, count);
}

}  // namespace ascendc

#endif  // ATANH_CUSTOM_KERNEL_H
