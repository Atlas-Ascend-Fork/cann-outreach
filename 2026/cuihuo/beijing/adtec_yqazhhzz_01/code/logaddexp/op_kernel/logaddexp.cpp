/*!
 * \file logaddexp.cpp
 * \brief Logaddexp 算子 kernel 入口
 */

#include "logaddexp.h"

enum class LogaddexpTilingKey : uint32_t
{
    TILING_KEY_LOGADDEXP_MODE_0 = 0,
    TILING_KEY_LOGADDEXP_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogaddexpTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(LogaddexpTilingKey::TILING_KEY_LOGADDEXP_MODE_0)) {
        NsLogaddexp::Logaddexp<half> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogaddexpTilingKey::TILING_KEY_LOGADDEXP_MODE_1)) {
        NsLogaddexp::Logaddexp<float> op;
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
    if constexpr (schMode == LOGADDEXP_TPL_SINGLE_TILE) {
        NsLogaddexp::Logaddexp<float>::RunSingleTile<true>(x, y, z, &tilingData);
    }
    if constexpr (schMode == LOGADDEXP_TPL_SINGLE_TILE_TAIL) {
        NsLogaddexp::Logaddexp<float>::RunSingleTile<false>(x, y, z, &tilingData);
    }
}
