/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 */

#include "silu.h"

template <typename DT_X>
__global__ __aicore__ void silu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SiluTilingData);
    GET_TILING_DATA_WITH_STRUCT(SiluTilingData, tilingData, tiling);
    NsSilu::Silu<DT_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}