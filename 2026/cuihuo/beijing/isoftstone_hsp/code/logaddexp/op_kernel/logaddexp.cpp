/*!
 * \file logaddexp.cpp
 * \brief Logaddexp 算子 kernel 入口
 */

#include "logaddexp.h"

extern "C" __global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogaddexpTilingData, tilingData, tiling);
    NsLogaddexp::Logaddexp<float> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}

