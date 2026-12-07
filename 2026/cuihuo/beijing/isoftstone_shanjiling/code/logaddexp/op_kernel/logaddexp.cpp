/*!
 * \file logaddexp.cpp
 * \brief Logaddexp 算子 kernel 入口
 */

#include "logaddexp.h"

template <uint32_t schMode>
__global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogaddexpTilingData, tilingData, tiling);
    if constexpr (schMode == LOGADDEXP_TPL_SCH_MODE_1) {
        NsLogaddexp::Logaddexp op;
        op.Init(x, y, z, tilingData);
        op.Process();
    }
}
