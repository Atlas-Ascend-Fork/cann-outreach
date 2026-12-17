#include <type_traits>
/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 */

#include "clip_by_value.h"

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    if constexpr (schMode == CLIPBYVALUE_FIXED_HALF || schMode == CLIPBYVALUE_FIXED_FLOAT) {
        using T = typename std::conditional<schMode == CLIPBYVALUE_FIXED_HALF, half, float>::type;
        constexpr auto length = schMode == CLIPBYVALUE_FIXED_HALF
            ? NsClipByValue::kFixedHalfLength : NsClipByValue::kFixedFloatLength;
        NsClipByValue::ProcessFixed<T, length>(x, clip_value_min, clip_value_max, y);
    } else {
        GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);
        using T = typename std::conditional<schMode == CLIPBYVALUE_TPL_SCH_MODE_0, half, float>::type;
        NsClipByValue::ClipByValue<T> op;
        if (op.Init(x, clip_value_min, clip_value_max, y, &tilingData)) {
            op.Process();
        }
    }
}
