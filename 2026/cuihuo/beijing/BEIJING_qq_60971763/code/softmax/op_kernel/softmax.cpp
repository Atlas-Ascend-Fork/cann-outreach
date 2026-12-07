#include "softmax.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, layout, tiling);
    if (layout.outer == 0) {
        return;
    }
    if constexpr (schMode == 0) {
        NsSoftmax::Softmax<half> op;
        op.Run(x, y, layout);
    } else if constexpr (schMode == 1) {
        NsSoftmax::Softmax<float> op;
        op.Run(x, y, layout);
    } else if constexpr (schMode == 2) {
        NsSoftmax::Softmax<bfloat16_t> op;
        op.Run(x, y, layout);
    }
}
