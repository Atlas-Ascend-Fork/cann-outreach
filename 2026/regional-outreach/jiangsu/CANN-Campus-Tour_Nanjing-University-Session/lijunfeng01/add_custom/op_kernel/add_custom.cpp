/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现（Ascend C）
 *
 * 对两个 2 维 [N2, N1] float16 ND 张量执行逐元素加法 z = x + y。
 * 实现方式：以 64 字节（32 个 half）为单位，将 x、y 从 GM 搬运到 UB，
 * 向量核执行 VectorAdd 后，将结果 z 从 UB 写回 GM。
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

namespace optiling {

/**
 * @brief 逐元素加法 Ascend C 实现
 *
 * @param xGm    输入 x 的 GM 地址
 * @param yGm    输入 y 的 GM 地址
 * @param zGm    输出 z 的 GM 地址
 * @param tiling tiling 数据
 */
void AddCustom(uint64_t xGm, uint64_t yGm, uint64_t zGm, TilingAddCustom *tiling)
{
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> xQue;
    TQue<QuePosition::VECIN, 1> yQue;
    TQue<QuePosition::VECOUT, 1> zQue;

    const uint32_t blockBytes = BLOCK_SIZE * sizeof(half); // 32 个 half = 64 字节
    const uint32_t loopCount = tiling->curSize / BLOCK_SIZE; // 完整块个数
    const uint32_t tailSize = tiling->curSize % BLOCK_SIZE;  // 尾部剩余元素数

    // 主体：每次处理 BLOCK_SIZE 个元素（64 字节，满足 MTE2 32 字节对齐要求）
    for (uint32_t i = 0; i < loopCount; i++) {
        const uint32_t byteOffset =
            static_cast<uint32_t>(tiling->curOffset + i * BLOCK_SIZE) * sizeof(half);

        pipe.InitQue(xQue, 1, blockBytes);
        pipe.InitQue(yQue, 1, blockBytes);
        pipe.InitQue(zQue, 1, blockBytes);

        pipe.BlockCopy(xGm, byteOffset, xQue, 0, blockBytes);
        pipe.BlockCopy(yGm, byteOffset, yQue, 0, blockBytes);

        LocalTensor<half> xBlock = xQue.AllocTensor<half>();
        LocalTensor<half> yBlock = yQue.AllocTensor<half>();
        LocalTensor<half> zBlock = zQue.AllocTensor<half>();

        pipe.WaitFinish();
        VectorAdd(zBlock, xBlock, yBlock);
        pipe.EnQue(zQue, zBlock);
        pipe.BlockCopy(zGm, byteOffset, zQue, 0, blockBytes);
        pipe.WaitFinish();
    }

    // 尾部：处理元素数不是 BLOCK_SIZE 整数倍的部分
    if (tailSize != 0) {
        const uint32_t tailBytes = tailSize * sizeof(half);
        const uint32_t byteOffset =
            static_cast<uint32_t>(tiling->curOffset + loopCount * BLOCK_SIZE) * sizeof(half);

        pipe.InitQue(xQue, 1, tailBytes);
        pipe.InitQue(yQue, 1, tailBytes);
        pipe.InitQue(zQue, 1, tailBytes);

        pipe.BlockCopy(xGm, byteOffset, xQue, 0, tailBytes);
        pipe.BlockCopy(yGm, byteOffset, yQue, 0, tailBytes);

        LocalTensor<half> xBlock = xQue.AllocTensor<half>();
        LocalTensor<half> yBlock = yQue.AllocTensor<half>();
        LocalTensor<half> zBlock = zQue.AllocTensor<half>();

        pipe.WaitFinish();
        VectorAdd(zBlock, xBlock, yBlock);
        pipe.EnQue(zQue, zBlock);
        pipe.BlockCopy(zGm, byteOffset, zQue, 0, tailBytes);
        pipe.WaitFinish();
    }
}

} // namespace optiling

/**
 * @brief add_custom 算子 Kernel 入口
 *
 * @param x      输入 x 的 GM 地址
 * @param y      输入 y 的 GM 地址
 * @param z      输出 z 的 GM 地址
 * @param tiling tiling 数据 GM 地址
 */
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    optiling::AddCustom(x, y, z, (optiling::TilingAddCustom *)tiling);
}
