/*!
 * \file less_equal.cpp
 * \brief LessEqual 算子 kernel 入口
 *
 * tiling 直接从 GM 读取标量字段，省掉 GET_TILING_DATA_WITH_STRUCT 的
 * GM->UB 结构拷贝和随之而来的整流水屏障；16384 固定 Shape 的判据在
 * RunLessEqual 内部完成。
 */

#include "less_equal.h"

enum class LessEqualTilingKey : uint32_t
{
    TILING_KEY_LESSEQUAL_HALF = 0,
    TILING_KEY_LESSEQUAL_FLOAT = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void less_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LessEqualTilingData);

    const __gm__ LessEqualTilingData* tilingData =
        reinterpret_cast<const __gm__ LessEqualTilingData*>(tiling);
    if (tilingData->totalNum == 0U) {
        return;
    }

    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESSEQUAL_HALF)) {
        NsLessEqual::RunLessEqual<half>(x1, x2, y, tilingData);
    }
    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESSEQUAL_FLOAT)) {
        NsLessEqual::RunLessEqual<float>(x1, x2, y, tilingData);
    }
}
