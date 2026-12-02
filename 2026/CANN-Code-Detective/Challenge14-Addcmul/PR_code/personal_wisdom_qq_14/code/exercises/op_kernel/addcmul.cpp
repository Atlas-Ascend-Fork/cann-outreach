/*!
 * \file addcmul.cpp
 * \brief Addcmul kernel 入口（wisdom_qq 独立实现）
 */

#include "addcmul.h"

template <typename DT_X>
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                   GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddcmulTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddcmulTilingData, td, tiling);
    WqFuseImpl::AddcmulExecutor<DT_X> exec;
    exec.Begin(input, x1, x2, y, &td);
    exec.Run();
}
