/*!
 * \file leakyrelu.cpp
 * \brief Leakyrelu 算子 kernel 入口（静态 Tensor 编程）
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

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ LeakyreluTilingData* tilingData =
        reinterpret_cast<const __gm__ LeakyreluTilingData*>(tiling);
    if (tilingData->totalLength == 0U) {
        return;
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(LeakyreluTilingKey::TILING_KEY_LEAKYRELU_MODE_0)) {
        NsLeakyrelu::Leakyrelu<half> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LeakyreluTilingKey::TILING_KEY_LEAKYRELU_MODE_1)) {
        NsLeakyrelu::Leakyrelu<float> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
}
