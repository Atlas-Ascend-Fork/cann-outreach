/*!
 * \file addcmul.cpp
 * \brief Addcmul 算子 kernel 入口
 */

#include "addcmul.h"

#include <type_traits>

template <uint32_t schMode>
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AddcmulTilingData);
    GET_TILING_DATA_WITH_STRUCT(AddcmulTilingData, tilingData, tiling);
    using DT_X = std::conditional_t<schMode == ADDCMUL_TPL_SCH_MODE_1, float, half>;
    NsAddcmul::Addcmul<DT_X> op;
    op.Init(input, x1, x2, y, &tilingData);
    op.Process();
}
