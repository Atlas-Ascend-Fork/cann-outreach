/*!
 * \file softmax.cpp
 * \brief Softmax 算子 kernel 入口
 */

#include "softmax.h"

enum class SoftmaxTilingKey : uint32_t
{
    TILING_KEY_SOFTMAX_MODE_0 = 0,
    TILING_KEY_SOFTMAX_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SoftmaxTilingKey::TILING_KEY_SOFTMAX_MODE_0)) {
        // float16 / bfloat16 共用同一条 tilingKey，运行时按 isBf16 区分
        if (tilingData.isBf16 != 0) {
            NsSoftmax::Softmax<bfloat16_t> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            NsSoftmax::Softmax<half> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
    if constexpr (schMode == static_cast<uint32_t>(SoftmaxTilingKey::TILING_KEY_SOFTMAX_MODE_1)) {
        NsSoftmax::Softmax<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
