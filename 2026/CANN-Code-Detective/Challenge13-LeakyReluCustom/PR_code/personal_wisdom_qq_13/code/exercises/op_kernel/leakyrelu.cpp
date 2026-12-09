/*!
 * \file leakyrelu.cpp
 * \brief LeakyReLU kernel 入口（wisdom_qq 独立实现）
 */

#include "leakyrelu.h"

template <typename DT_X>
__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, td, tiling);
    WqActImpl::LeakyReluExecutor<DT_X> exec;
    exec.Begin(x, y, &td);
    exec.Run();
}
