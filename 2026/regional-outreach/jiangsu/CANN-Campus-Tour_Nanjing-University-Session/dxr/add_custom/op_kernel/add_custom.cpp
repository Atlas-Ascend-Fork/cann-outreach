/**
 * @file add_custom.cpp
 * @brief add_custom 算子 kernel 实现 (Ascend C)
 *
 * 算子功能: z = x + y (逐元素加法)
 * 输入: x, y — float16, ND 格式, 2 维
 * 输出: z    — float16, ND 格式, 2 维
 *
 * 数据流:
 *   GM(x,y) --CopyIn--> UB(localX, localY) --Add--> UB(localZ) --CopyOut--> GM(z)
 *
 * tiling 约定 (见 op_host/add_custom_tiling.h):
 *   每个 AIV 核负责 [curBlock * blockDim, ...) 起连续 blockDim 个元素,
 *   最后一个核负责剩余数据 (不超过 blockDim 个)。
 */

#include "add_custom_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    // 获取 host 端计算好的 tiling 参数
    optiling::TilingData *tilingData = GetTilingData<optiling::TilingData>(tiling);

    // 申请 UB buffer (以元素个数申请, 框架内部按 32 字节对齐分配)
    __shared__ __align__(VEC_ALIGNMENT) LocalTensor<float16> localX;
    __shared__ __align__(VEC_ALIGNMENT) LocalTensor<float16> localY;
    __shared__ __align__(VEC_ALIGNMENT) LocalTensor<float16> localZ;
    localX.Alloc<TPosition::A>(tilingData->blockDim);
    localY.Alloc<TPosition::B>(tilingData->blockDim);
    localZ.Alloc<TPosition::C>(tilingData->blockDim);

    // 获取当前核编号, 计算本核负责的 [offset, offset + curLen) 数据段
    uint32_t curBlock = GetBlockIdx();
    uint32_t offset = curBlock * tilingData->blockDim;
    uint32_t curLen = tilingData->blockDim;
    if (offset + curLen > tilingData->totalLen) {
        curLen = tilingData->totalLen - offset;
    }

    // 数据搬运: GM -> UB
    CopyIn(localX, x + offset, curLen);
    CopyIn(localY, y + offset, curLen);

    // 向量计算: z = x + y
    Add(localZ, localX, localY, curLen);

    // 数据搬运: UB -> GM
    CopyOut(z + offset, localZ, curLen);

    // 释放 UB buffer
    localX.Free<TPosition::A>();
    localY.Free<TPosition::B>();
    localZ.Free<TPosition::C>();
}
