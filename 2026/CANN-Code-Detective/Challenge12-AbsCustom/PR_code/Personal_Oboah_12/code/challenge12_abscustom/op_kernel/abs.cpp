/*!
 * \file abs.cpp
 * \brief Abs 算子 kernel 入口
 */

#include "abs.h"

// calcMode 为模板实例编号（即 tilingKey）：ABS_TPL_MODE_FP16(0) -> half 实例，
// ABS_TPL_MODE_FP32(1) -> float 实例
template <uint32_t calcMode>
__global__ __aicore__ void abs(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AbsTilingData);
    GET_TILING_DATA_WITH_STRUCT(AbsTilingData, tilingData, tiling);
    if constexpr (calcMode == ABS_TPL_MODE_FP32) {
        NsAbs::Abs<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (calcMode == ABS_TPL_MODE_FP16) {
        NsAbs::Abs<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
