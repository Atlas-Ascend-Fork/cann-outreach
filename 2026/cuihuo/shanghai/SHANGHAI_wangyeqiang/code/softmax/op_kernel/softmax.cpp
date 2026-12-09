#include "softmax.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    if constexpr (schMode == SOFTMAX_TPL_SCH_MODE_0) {
        NsSoftmax::Softmax<half> op;
        op.Run(x, y, tilingData);
    } else if constexpr (schMode == SOFTMAX_TPL_SCH_MODE_1) {
        NsSoftmax::Softmax<float> op;
        op.Run(x, y, tilingData);
    } else if constexpr (schMode == SOFTMAX_TPL_SCH_MODE_2) {
        NsSoftmax::Softmax<bfloat16_t> op;
        op.Run(x, y, tilingData);
    }
}
