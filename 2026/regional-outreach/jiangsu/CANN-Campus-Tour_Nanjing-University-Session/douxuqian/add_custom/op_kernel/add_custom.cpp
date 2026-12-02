/**
 * add_custom 算子 kernel (Ascend C)
 * 功能: z = x + y, 2D ND float16 逐元素加法, 多核并行
 */
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void AddCustomKernel(const GM_ADDR x, const GM_ADDR y, GM_ADDR z, const GM_ADDR tiling)
{
    TPipe tPipe;
    const add_custom::AddCustomTiling *tilingParams = tiling;
    if (tilingParams->count == 0) {
        return;
    }

    constexpr int64_t blockDim = add_custom::BLOCK_DIM;

    TBuf<TPosition::VECIN> bufX;
    TBuf<TPosition::VECIN> bufY;
    TBuf<TPosition::VECOUT> bufZ;
    tPipe.InitBuffer(bufX, blockDim * sizeof(T), 1);
    tPipe.InitBuffer(bufY, blockDim * sizeof(T), 1);
    tPipe.InitBuffer(bufZ, blockDim * sizeof(T), 1);

    LocalTensor<T> localX = bufX.Get<T>();
    LocalTensor<T> localY = bufY.Get<T>();
    LocalTensor<T> localZ = bufZ.Get<T>();

    // 按核均分数据块
    const uint32_t coreId = GetBlockDim();
    const uint32_t coreNum = GetBlockDimCount();
    const int64_t blockPerCore = (tilingParams->blockCount + coreNum - 1) / coreNum;
    int64_t startBlock = static_cast<int64_t>(coreId) * blockPerCore;
    int64_t endBlock = startBlock + blockPerCore;
    if (endBlock > tilingParams->blockCount) {
        endBlock = tilingParams->blockCount;
    }

    for (int64_t block = startBlock; block < endBlock; ++block) {
        const int64_t blockLen = (block == tilingParams->blockCount - 1) ? tilingParams->lastBlockDim : blockDim;
        if (blockLen < blockDim) {
            // 最后一块不足一个 block: 用 0 补齐参与计算, 只写回有效部分
            tPipe.DataCopyPad(localX, x, blockLen, blockDim, 0);
            tPipe.DataCopyPad(localY, y, blockLen, blockDim, 0);
            tPipe.VectorAdd(localZ, localX, localY, blockDim);
            tPipe.DataCopy(z, localZ, blockLen);
        } else {
            tPipe.DataCopy(localX, x, blockLen);
            tPipe.DataCopy(localY, y, blockLen);
            tPipe.VectorAdd(localZ, localX, localY, blockDim);
            tPipe.DataCopy(z, localZ, blockLen);
        }
        x += blockLen;
        y += blockLen;
        z += blockLen;
    }
    tPipe.ClearBuffer();
}

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    AddCustomKernel<float16_t>(x, y, z, tiling);
}
