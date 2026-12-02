#pragma once

#ifdef __CCE_KT_TEST__
#include "tests/utils/tik_lib/tik_tiling.h"
#else
#include "kernel_tiling/kernel_tiling.h"
#endif

// tiling结构体: kernel与host侧共享的切分信息
struct KernelAddTilingData {
    uint32_t totalLength; // N2 * N1
    uint32_t tileNum;     // 每个Core内部循环次数
};

#define GET_TILING_DATA(tilingData, tiling, TilingType) \
    TilingType tilingData;                              \
    CopyTilingData(&tilingData, tiling);

__global__ __aicore__ void CopyTilingData(KernelAddTilingData *tilingData, GM_ADDR tiling)
{
    __gm__ KernelAddTilingData *tilingPtr = reinterpret_cast<__gm__ KernelAddTilingData *>(tiling);
    tilingData->totalLength = tilingPtr->totalLength;
    tilingData->tileNum = tilingPtr->tileNum;
}
