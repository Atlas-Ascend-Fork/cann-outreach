/*!
 * \file sqrt.cpp
 * \brief Sqrt kernel 入口（wisdom_qq 独立实现）
 *
 * 模板维度为输入 dtype，由 tiling_key.h 的声明自动分发到
 * float / float16 两个实例。
 */

#include "sqrt.h"

template <typename DT_X>
__global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SqrtTilingData);
    GET_TILING_DATA_WITH_STRUCT(SqrtTilingData, td, tiling);
    WqSqrtImpl::SqrtExecutor<DT_X> exec;
    exec.Begin(x, y, &td);
    exec.Run();
}
