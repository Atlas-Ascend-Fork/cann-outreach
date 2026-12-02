/*!
 * \file add_custom.cpp
 * \brief add_custom 算子 kernel 入口（__global__ 函数）
 *
 * 通过 tiling key 实例化 DT_X = C_DT_FLOAT16，
 * 读取 tiling 数据后调用 Kernel 类的 Init / Process。
 */

#include "add_custom.h"

template <typename DT_X>
__global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tilingData, tiling);
    NsAddCustom::AddCustom<DT_X> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
