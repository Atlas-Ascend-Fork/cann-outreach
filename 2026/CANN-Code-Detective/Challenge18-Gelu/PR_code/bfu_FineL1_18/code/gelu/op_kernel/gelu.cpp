/*!
 * \file gelu.cpp
 * \brief Gelu 算子 kernel 入口
 */
#include "gelu.h"

template <uint32_t schMode>
__global__ __aicore__ void gelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GeluTilingData);
    AscendC::InitSocState();
    if constexpr (schMode == GELU_FP16_SINGLE || schMode == GELU_FP32_SINGLE) {
        const uint32_t offset = AscendC::GetBlockIdx() * NsGelu::SINGLE_TILE;
        if constexpr (schMode == GELU_FP16_SINGLE) {
            NsGelu::RunTile<half, true>(x, y, offset, NsGelu::SINGLE_TILE);
        } else {
            NsGelu::RunTile<float, true>(x, y, offset, NsGelu::SINGLE_TILE);
        }
    } else {
        GET_TILING_DATA_WITH_STRUCT(GeluTilingData, tilingData, tiling);
        if constexpr (schMode == GELU_FP16) {
            NsGelu::RunGeneral<half>(x, y, tilingData);
        } else {
            NsGelu::RunGeneral<float>(x, y, tilingData);
        }
    }
}
