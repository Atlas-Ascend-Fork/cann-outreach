/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 */

#include "clip_by_value.h"

enum class ClipByValueTilingKey : uint32_t
{
    TILING_KEY_CLIPBYVALUE_MODE_0 = 0,
    TILING_KEY_CLIPBYVALUE_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);
    // 直接在 kernel 入口从 GM 读取 tiling 字段，避免 GET_TILING_DATA 在 AIV 上的
    // "GM->UB 拷贝 + MTE2->S 同步 + PIPE_ALL barrier" 固定开销（msprof 实测约快 8%）。
    const __gm__ int64_t* tilingPtr = reinterpret_cast<const __gm__ int64_t*>(tiling);
    ClipByValueTilingData tilingData;
    tilingData.totalNum = tilingPtr[0];
    tilingData.blockFactor = tilingPtr[1];
    tilingData.ubFactor = tilingPtr[2];
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_0)) {
        NsClipByValue::ClipByValue<half> op;
        op.Init(x, clip_value_min, clip_value_max, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_1)) {
        NsClipByValue::ClipByValue<float> op;
        op.Init(x, clip_value_min, clip_value_max, y, &tilingData);
        op.Process();
    }
}
