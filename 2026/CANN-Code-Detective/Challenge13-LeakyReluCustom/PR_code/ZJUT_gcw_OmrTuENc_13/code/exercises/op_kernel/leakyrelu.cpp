/*!
 * \file leakyrelu.cpp
 * \brief Leakyrelu 算子 kernel 入口
 */

#include "leakyrelu.h"

template <uint32_t schMode>
__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);
    // tiling 侧下发：fp32 -> SCH_MODE_1，fp16/bf16 -> SCH_MODE_0
    if (schMode == LEAKYRELU_TPL_SCH_MODE_1) {
        NsLeakyrelu::Leakyrelu<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else {
        NsLeakyrelu::Leakyrelu<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
