/*!
 * \file less_equal.cpp
 * \brief LessEqual 算子 kernel 入口
 */

#include "less_equal.h"

template <uint32_t schMode>
__global__ __aicore__ void less_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LessEqualTilingData);
    GET_TILING_DATA_WITH_STRUCT(LessEqualTilingData, tilingData, tiling);
    if constexpr (schMode == LESSEQUAL_TPL_SCH_MODE_0) {
        NsLessEqual::LessEqual<half> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == LESSEQUAL_TPL_SCH_MODE_1) {
        NsLessEqual::LessEqual<float> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    }
}
