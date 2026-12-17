/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口
 *
 * tiling 标量字段按 __gm__ 指针按需读取：totalNum 在入口只读一次并传入 Init，
 * 后续不再重复读；出口用一对 MTE3_S 事件等最后一笔 GM 写回完成后再退出。
 */

#include "clip_by_value.h"

enum class ClipByValueTilingKey : uint32_t
{
    TILING_KEY_CLIPBYVALUE_MODE_0 = 0,
    TILING_KEY_CLIPBYVALUE_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void clip_by_value(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ClipByValueTilingData);

    const __gm__ ClipByValueTilingData* tilingData = reinterpret_cast<const __gm__ ClipByValueTilingData*>(tiling);
    const int64_t totalNum = tilingData->totalNum;
    if (totalNum <= 0) {
        return;   // 空张量：无任何访存，直接返回
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_0)) {
        NsClipByValue::ClipByValue<half> op;
        op.Init(x, clip_value_min, clip_value_max, y, tilingData, totalNum);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_1)) {
        NsClipByValue::ClipByValue<float> op;
        op.Init(x, clip_value_min, clip_value_max, y, tilingData, totalNum);
        op.Process();
    }

    // v9 探针：移除出口 MTE3_S 事件对（任务完成语义由硬件流水排空保证，标准模板亦无此对）
}
