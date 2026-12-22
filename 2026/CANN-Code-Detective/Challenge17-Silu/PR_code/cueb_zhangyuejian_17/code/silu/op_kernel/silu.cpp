/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 *
 * tiling 字段直接从 GM 读，不用 GET_TILING_DATA_WITH_STRUCT：
 * 那个宏会先拷到 UB 再同步，多一次 MTE2 + barrier，对 16384 元素这种小算子很亏。
 */

#include "silu.h"

template <uint32_t schMode>
__global__ __aicore__ void silu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SiluTilingData);

    const __gm__ SiluTilingData* tilingData = reinterpret_cast<const __gm__ SiluTilingData*>(tiling);
    const int64_t totalNum = tilingData->totalNum;
    if (totalNum <= 0) {
        return;
    }

    if constexpr (schMode == SILU_TPL_SCH_MODE_0) {
        NsSilu::Silu<half> op;
        op.Init(x, y, tilingData, totalNum);
        op.Process();
    }
    if constexpr (schMode == SILU_TPL_SCH_MODE_1) {
        NsSilu::Silu<float> op;
        op.Init(x, y, tilingData, totalNum);
        op.Process();
    }
}
