#include "softmax.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, data, tiling);
    if constexpr (schMode == 0) {
        if (data.isBfloat) {
            NsSoftmax::Kernel<bfloat16_t> op;
            op.Run(x, y, data);
        } else {
            NsSoftmax::Kernel<half> op;
            op.Run(x, y, data);
        }
    } else {
        NsSoftmax::Kernel<float> op;
        op.Run(x, y, data);
    }
}
