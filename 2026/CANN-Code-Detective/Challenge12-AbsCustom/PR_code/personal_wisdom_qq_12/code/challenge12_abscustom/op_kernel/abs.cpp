/*!
 * \file abs.cpp
 * \brief Abs kernel 入口（wisdom_qq 独立实现）
 */

#include "abs.h"

template <typename DT_X>
__global__ __aicore__ void abs(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AbsTilingData);
    GET_TILING_DATA_WITH_STRUCT(AbsTilingData, td, tiling);
    WqAbsImpl::AbsExecutor<DT_X> exec;
    exec.Begin(x, y, &td);
    exec.Run();
}
