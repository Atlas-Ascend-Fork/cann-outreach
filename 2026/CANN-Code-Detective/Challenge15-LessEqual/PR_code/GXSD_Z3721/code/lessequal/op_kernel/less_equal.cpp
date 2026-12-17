/*!
 * \file less_equal.cpp
 * \brief LessEqual 算子 kernel 入口
 */

#include "less_equal.h"

enum class LessEqualTilingKey : uint32_t
{
    TILING_KEY_LESSEQUAL_MODE_0 = 0,
    TILING_KEY_LESSEQUAL_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void less_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LessEqualTilingData);
    const __gm__ LessEqualTilingData* tilingData = reinterpret_cast<const __gm__ LessEqualTilingData*>(tiling);
    const int64_t totalNum = tilingData->totalNum;
    if (totalNum <= 0) {
        return;
    }
    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESSEQUAL_MODE_0)) {
        NsLessEqual::LessEqual<half> op;
        op.Init(x1, x2, y, tilingData, totalNum);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESSEQUAL_MODE_1)) {
        NsLessEqual::LessEqual<float> op;
        op.Init(x1, x2, y, tilingData, totalNum);
        op.Process();
    }
}
