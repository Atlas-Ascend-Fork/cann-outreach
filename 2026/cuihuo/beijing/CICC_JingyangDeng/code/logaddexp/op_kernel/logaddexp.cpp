/*!
 * \file logaddexp.cpp
 * \brief Logaddexp 算子 kernel 入口
 */

#include "logaddexp.h"

enum class LogaddexpTilingKey : uint32_t {
    TILING_KEY_LOGADDEXP_EXACT = 0,
    TILING_KEY_LOGADDEXP_POLY = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogaddexpTilingData, tilingData, tiling);
    (void)workspace;
    if constexpr (schMode == static_cast<uint32_t>(LogaddexpTilingKey::TILING_KEY_LOGADDEXP_EXACT)) {
        NsLogaddexp::Logaddexp<float, false> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    } else {
        NsLogaddexp::Logaddexp<float, true> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}
