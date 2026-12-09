/*!

 * \file leakyrelu.cpp

 * \brief Leakyrelu 算子 kernel 入口

 */



#include "leakyrelu.h"



enum class LeakyreluTilingKey : uint32_t

{

    TILING_KEY_LEAKYRELU_MODE_0 = 0,

    TILING_KEY_LEAKYRELU_MODE_1 = 1,

};



template <uint32_t schMode>

__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)

{

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    if constexpr (schMode == LEAKYRELU_FP16_DEFAULT_SLOPE) {
        NsLeakyrelu::RunFixed<half, true>(x, y, tiling);
    } else if constexpr (schMode == LEAKYRELU_FP32_DEFAULT_SLOPE) {
        NsLeakyrelu::RunFixed<float, true>(x, y, tiling);
    } else if constexpr (schMode == LEAKYRELU_FP16_FIXED) {
        NsLeakyrelu::RunFixed<half, false>(x, y, tiling);
    } else if constexpr (schMode == LEAKYRELU_FP32_FIXED) {
        NsLeakyrelu::RunFixed<float, false>(x, y, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);
        if constexpr (schMode == LEAKYRELU_TPL_SCH_MODE_0) {
            NsLeakyrelu::Leakyrelu<half> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            NsLeakyrelu::Leakyrelu<float> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
}
