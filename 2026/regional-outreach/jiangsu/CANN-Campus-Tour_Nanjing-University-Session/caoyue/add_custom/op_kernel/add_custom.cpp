/*!
 * \file add_custom.cpp
 * \brief add_custom 算子 kernel 入口（Ascend C）
 *
 * 入口签名遵循 custom 算子规范：
 *   x/y/z 为 GM 地址，workspace 本算子不使用，tiling 为 host 下发的 tiling 数据。
 * 通过 REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT 读取 tiling，
 * 再实例化 NsAddCustom::AddCustom<DT_X> 完成逐元素加法。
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