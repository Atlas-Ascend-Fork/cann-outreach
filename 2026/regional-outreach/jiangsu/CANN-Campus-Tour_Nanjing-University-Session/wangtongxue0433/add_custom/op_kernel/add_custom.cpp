/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Kernel 侧实现: z = x + y (逐元素加法)
 *
 * - x、y、z 均为 float16、2 维 (ND) 张量，例如 [N2, N1];
 * - Kernel 依据 tiling 划分逐块处理数据: 每轮从 GM 载入 curBlockDimCount 个
 *   元素的 x、y 到 UB，执行向量逐元素加法，再将结果写回 GM 的 z;
 * - 通过 TPipe / TQue 实现 GM->UB 加载、计算、UB->GM 存储的流水调度。
 */
#include "kernel_operator.h"

#include "tiling_key.h"

/**
 * @brief 从 GM 地址获取 tiling 数据
 */
static TilingData *GetTiling(GM_ADDR tilingAddr)
{
    return reinterpret_cast<TilingData *>(tilingAddr);
}

extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    TilingData *tilingData = GetTiling(tiling);

    TPipe pipe;
    TBuf<CalMode::VECTOR> tBuf{pipe.GetTBuf<CalMode::VECTOR>()};

    TQue<QuePosition::VECTOR_UB, 4, CalMode::VECTOR, DataDist::NoDist, BlockDimCnt::BD1> xQue{pipe};
    TQue<QuePosition::VECTOR_UB, 4, CalMode::VECTOR, DataDist::NoDist, BlockDimCnt::BD1> yQue{pipe};
    TQue<QuePosition::VECTOR_UB, 4, CalMode::VECTOR, DataDist::NoDist, BlockDimCnt::BD1> zQue{pipe};

    const uint32_t totalBlockCnt = tilingData->totalBlockCnt;
    const uint32_t curBlockDimCount = tilingData->curBlockDimCount;
    const int32_t curBlockOffset = tilingData->curBlockOffset;

    for (int32_t i = 0; i < totalBlockCnt; i++) {
        TTensor<DataType::FP16> xLocal = xQue.AllocTensor<DataType::FP16>();
        TTensor<DataType::FP16> yLocal = yQue.AllocTensor<DataType::FP16>();
        TTensor<DataType::FP16> zLocal = zQue.AllocTensor<DataType::FP16>();
        pipe.InitBuffer(xLocal, 1);
        pipe.InitBuffer(yLocal, 1);
        pipe.InitBuffer(zLocal, 1);

        const int32_t blockOffset = curBlockOffset + i * curBlockDimCount;
        xQue.DataLoad(xLocal, x + blockOffset, curBlockDimCount);
        yQue.DataLoad(yLocal, y + blockOffset, curBlockDimCount);
        zLocal = xLocal + yLocal;
        zQue.DataStore(zLocal, z + blockOffset, curBlockDimCount);

        pipe.ClearBuffer(xLocal, 1);
        pipe.ClearBuffer(yLocal, 1);
        pipe.ClearBuffer(zLocal, 1);
    }
    pipe.Wait();
}
