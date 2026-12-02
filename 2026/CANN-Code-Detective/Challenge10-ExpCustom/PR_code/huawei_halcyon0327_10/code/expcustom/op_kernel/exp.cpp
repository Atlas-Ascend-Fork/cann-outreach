#include "exp.h"

template <uint32_t schMode>
__global__ __aicore__ void exp(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ExpTilingData);
    if constexpr (schMode == EXP_TPL_SCH_MODE_0) {
        NsExp::Compute<half>(x, y);
    } else if constexpr (schMode == EXP_TPL_SCH_MODE_1) {
        NsExp::Compute<float>(x, y);
    }
}
