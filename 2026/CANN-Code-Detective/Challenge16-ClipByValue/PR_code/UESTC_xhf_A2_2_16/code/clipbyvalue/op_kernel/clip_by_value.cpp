#include "clip_by_value.h"

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR minValue, GM_ADDR maxValue, GM_ADDR y,
                                        GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);
    if constexpr (schMode == CLIPBYVALUE_TPL_SCH_MODE_0) {
        NsClipByValue::ClipByValue<half> kernel;
        kernel.Init(x, minValue, maxValue, y, &tilingData);
        kernel.Process();
    } else if constexpr (schMode == CLIPBYVALUE_TPL_SCH_MODE_1) {
        NsClipByValue::ClipByValue<float> kernel;
        kernel.Init(x, minValue, maxValue, y, &tilingData);
        kernel.Process();
    }
}
