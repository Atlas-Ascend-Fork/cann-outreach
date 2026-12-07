/*!
 * \file softmax.cpp
 * \brief Softmax 算子 kernel 入口
 */

#include "softmax.h"

enum class SoftmaxTilingKey : uint32_t
{
    TILING_KEY_SOFTMAX_MODE_0 = 0,
    TILING_KEY_SOFTMAX_MODE_1 = 1,
    TILING_KEY_SOFTMAX_MODE_2 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SoftmaxTilingKey::TILING_KEY_SOFTMAX_MODE_0)) {
        NsSoftmax::Softmax<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SoftmaxTilingKey::TILING_KEY_SOFTMAX_MODE_1)) {
        NsSoftmax::Softmax<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SoftmaxTilingKey::TILING_KEY_SOFTMAX_MODE_2)) {
        NsSoftmax::Softmax<bfloat16_t> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
