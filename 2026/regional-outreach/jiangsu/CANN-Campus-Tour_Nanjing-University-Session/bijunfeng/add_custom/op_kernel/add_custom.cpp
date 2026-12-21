/**
 * @file add_custom.cpp
 * @brief add_custom 的 Kernel 入口。
 *
 * 模板参数 DT_X 由 TilingKey 决定，本工程只注册 float16（C_DT_FLOAT16）。
 */
#include "add_custom.h"

template <typename DT_X>
__global__ __aicore__ void add_custom(
    GM_ADDR x,
    GM_ADDR y,
    GM_ADDR z,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddCustomTilingData, tilingData, tiling);

    NsAddCustom::AddCustomKernel<DT_X> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
