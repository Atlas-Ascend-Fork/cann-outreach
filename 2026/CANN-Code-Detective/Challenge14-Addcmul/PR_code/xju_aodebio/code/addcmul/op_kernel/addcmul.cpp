/*!
 * \file addcmul.cpp
 * \brief Addcmul 算子 kernel 入口
 */

#include "addcmul.h"

template <uint32_t schMode>
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddcmulTilingData);
    if constexpr (schMode == ADDCMUL_FP16_TILE1024) {
        NsAddcmul::Run<half, 1024, true>(input, x1, x2, y, nullptr);
    } else if constexpr (schMode == ADDCMUL_FP32_TILE1024) {
        NsAddcmul::Run<float, 1024, true>(input, x1, x2, y, nullptr);
    } else if constexpr (schMode == ADDCMUL_FP16_SCALED_TILE1024) {
        NsAddcmul::Run<half, 1024, false, true>(input, x1, x2, y, nullptr);
    } else if constexpr (schMode == ADDCMUL_FP32_SCALED_TILE1024) {
        NsAddcmul::Run<float, 1024, false, true>(input, x1, x2, y, nullptr);
    } else {
        GET_TILING_DATA_WITH_STRUCT(AddcmulTilingData, tilingData, tiling);
        if constexpr (schMode == ADDCMUL_TPL_SCH_MODE_0) {
            NsAddcmul::Run<half>(input, x1, x2, y, &tilingData);
        } else {
            NsAddcmul::Run<float>(input, x1, x2, y, &tilingData);
        }
    }
}
