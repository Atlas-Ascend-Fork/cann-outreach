#include "logaddexp.h"

template <uint32_t schMode>
__global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_PTR_WITH_STRUCT(LogaddexpTilingData, td, tiling);
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_0)) {
        NsLogaddexp::RunFp32SingleAligned(x, y, z, td);
    }
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_1)) {
        NsLogaddexp::RunFp32SingleTail(x, y, z, td);
    }
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_2)) {
        NsLogaddexp::RunFp32Stagger2Aligned(x, y, z, td);
    }
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_3)) {
        NsLogaddexp::RunFp32Stagger2Tail(x, y, z, td);
    }
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_4)) {
        NsLogaddexp::RunFp32Stream6Tail(x, y, z, td);
    }
    if constexpr (schMode == static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_5)) {
        NsLogaddexp::RunFp32Stream6Aligned(x, y, z, td);
    }
}
