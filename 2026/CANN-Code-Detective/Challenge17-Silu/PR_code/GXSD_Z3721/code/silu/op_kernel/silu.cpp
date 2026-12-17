/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 *
 * tiling 标量按 __gm__ 指针只读一次：totalNum 在入口读入后传参。
 */

#include "silu.h"

enum class SiluTilingKey : uint32_t
{
    TILING_KEY_SILU_MODE_0 = 0,
    TILING_KEY_SILU_MODE_1 = 1,
};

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

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_0)) {
        NsSilu::Silu<half> op;
        op.Init(x, y, tilingData, totalNum);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_1)) {
        NsSilu::Silu<float> op;
        op.Init(x, y, tilingData, totalNum);
        op.Process();
    }
}
