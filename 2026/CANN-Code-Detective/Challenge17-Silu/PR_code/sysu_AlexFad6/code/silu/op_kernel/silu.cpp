/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 */

#include "silu.h"

enum class SiluTilingKey : uint32_t
{
    TILING_KEY_SILU_MODE_0 = 0,
    TILING_KEY_SILU_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void silu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SiluTilingData);
    // 直接在 kernel 入口从 GM 读取 tiling 字段，避免 GET_TILING_DATA 在 AIV 上的
    // "GM->UB 拷贝 + MTE2->S 同步 + PIPE_ALL barrier" 固定开销（msprof 实测约快 8%）。
    const __gm__ int64_t* tilingPtr = reinterpret_cast<const __gm__ int64_t*>(tiling);
    SiluTilingData tilingData;
    tilingData.totalNum = tilingPtr[0];
    tilingData.blockFactor = tilingPtr[1];
    tilingData.ubFactor = tilingPtr[2];
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_0)) {
        NsSilu::Silu<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_1)) {
        NsSilu::Silu<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
