/*!
 * \file gelu.cpp
 * \brief Gelu 算子 kernel 入口
 *
 * tiling 字段直接从 GM 读，不用 GET_TILING_DATA_WITH_STRUCT：
 * 那个宏会先拷到 UB 再同步，多一次 MTE2 + barrier，对 16384 元素这种小算子很亏。
 */

#include "gelu.h"

enum class GeluTilingKey : uint32_t
{
    TILING_KEY_GELU_MODE_0 = 0,
    TILING_KEY_GELU_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void gelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(GeluTilingData);

    const __gm__ GeluTilingData* tilingData = reinterpret_cast<const __gm__ GeluTilingData*>(tiling);
    if (tilingData->totalNum <= 0) {
        return;
    }

    if constexpr (schMode == static_cast<uint32_t>(GeluTilingKey::TILING_KEY_GELU_MODE_0)) {
        NsGelu::Gelu<half> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(GeluTilingKey::TILING_KEY_GELU_MODE_1)) {
        NsGelu::Gelu<float> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
}