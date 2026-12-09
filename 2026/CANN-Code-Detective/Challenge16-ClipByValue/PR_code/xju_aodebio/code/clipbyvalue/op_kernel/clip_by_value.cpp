/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 */

#include "clip_by_value.h"

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    if constexpr (schMode == CLIPBYVALUE_FP16_TILE1024) {
        NsClipByValue::Clip<half, 1024>(x, clip_value_min, clip_value_max, y, nullptr);
    } else if constexpr (schMode == CLIPBYVALUE_FP32_TILE1024) {
        NsClipByValue::Clip<float, 1024>(x, clip_value_min, clip_value_max, y, nullptr);
    } else {
        GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);
        if constexpr (schMode == CLIPBYVALUE_TPL_SCH_MODE_0) {
            NsClipByValue::Clip<half>(x, clip_value_min, clip_value_max, y, &tilingData);
        } else {
            NsClipByValue::Clip<float>(x, clip_value_min, clip_value_max, y, &tilingData);
        }
    }
}
