/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 *
 * 模板参数为 tiling key（非类型 uint），不是 typename DT_X：
 *   线上脚手架由 tiling_key.h 生成 clip_by_value_0_tilingkey / clip_by_value_1_tilingkey
 *   两个入口，框架按 tilingKey 数值实例化，写成 template <typename DT_X> 会报
 *   "invalid explicitly-specified argument for template parameter 'DT_X'"。
 * 约定：0 -> float，1 -> half（与 tiling 侧 ASCENDC_TPL_SEL_PARAM 的 dtype 顺序一致）
 */

#include "clip_by_value.h"

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);

    if constexpr (schMode == 0) {
        // float32 实例
        NsClipByValue::ClipByValue<float> op;
        op.Init(x, clipValueMin, clipValueMax, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == 1) {
        // float16 实例
        NsClipByValue::ClipByValue<half> op;
        op.Init(x, clipValueMin, clipValueMax, y, &tilingData);
        op.Process();
    }
}
