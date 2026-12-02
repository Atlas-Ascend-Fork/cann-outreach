/*!
 * \file leakyrelu.cpp
 * \brief Leakyrelu 算子 kernel 入口
 */

#include "leakyrelu.h"

template <typename DT_X>
__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);
    NsLeakyrelu::Leakyrelu<DT_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}

// Compatibility entry for historical CPU UTs that instantiate leakyrelu<1>.
// This overload does not replace the data-type template used by the Host.
// Mode 1 runs the float kernel; mode 0 runs the half kernel.
template <uint32_t legacyMode>
__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);

    if constexpr (legacyMode == 1U) {
        NsLeakyrelu::Leakyrelu<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else {
        NsLeakyrelu::Leakyrelu<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
