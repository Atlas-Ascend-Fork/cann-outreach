/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 */

#include "clip_by_value.h"

template <typename DT_X>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClipByValueTilingData, tilingData, tiling);
    NsClipByValue::ClipByValue<DT_X> op;
    op.Init(x, clip_value_min, clip_value_max, y, &tilingData);
    op.Process();
}
