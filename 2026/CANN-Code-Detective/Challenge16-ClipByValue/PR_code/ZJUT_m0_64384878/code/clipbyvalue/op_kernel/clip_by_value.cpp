/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 */

#include "clip_by_value.h"

enum class ClipByValueTilingKey : uint32_t {
    SCH_MODE_HALF = 0,
    SCH_MODE_FLOAT = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::SCH_MODE_HALF)) {
        NsClipByValue::ClipByValue<half> op;
        op.Init(x, clipValueMin, clipValueMax, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::SCH_MODE_FLOAT)) {
        NsClipByValue::ClipByValue<float> op;
        op.Init(x, clipValueMin, clipValueMax, y, &tilingData);
        op.Process();
    }
}
