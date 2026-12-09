/*!
 * \file softmax.cpp
 * \brief Softmax device entry.
 */
#include "softmax.h"
#include "softmax_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    if constexpr (schMode == SOFTMAX_FP16) {
        NsSoftmax::Softmax<half, true> op;
        op.Init(x, y, tilingData);
        op.Process();
    } else if constexpr (schMode == SOFTMAX_FP32) {
        NsSoftmax::Softmax<float> op;
        op.Init(x, y, tilingData);
        op.Process();
    } else if constexpr (schMode == SOFTMAX_BF16) {
        NsSoftmax::Softmax<bfloat16_t> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
}
