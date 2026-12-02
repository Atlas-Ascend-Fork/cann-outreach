/*!
 * \file clip_by_value.cpp
 * \brief ClipByValue 算子 kernel 入口（平台模板 UINT schMode 签名）
 *
 * schMode==MODE_0 走 half(fp16) 实例、schMode==MODE_1 走 float(fp32) 实例，
 * 与 host 侧 clip_by_value_tiling.cpp 的 dtype→key 映射一致
 * （同款先例：C13 leakyrelu / C14 addcmul 平台模板 op_kernel 入口派发写法）。
 * tiling 标量字段直接从 GM 读取（C13 判机赢家同款），免 GM->UB 结构拷贝
 * 与 GET_TILING_DATA_WITH_STRUCT 的 PIPE_ALL 屏障。
 * 16384=8核x2048 固定直线快路径由 clip_by_value.h 内运行时判据进入。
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

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ ClipByValueTilingData* tilingData =
        reinterpret_cast<const __gm__ ClipByValueTilingData*>(tiling);
    if (tilingData->totalNum == 0) {
        return;
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_0)) {
        NsClipByValue::ClipByValue<half> op;
        op.Init(x, clip_value_min, clip_value_max, y, tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ClipByValueTilingKey::TILING_KEY_CLIPBYVALUE_MODE_1)) {
        NsClipByValue::ClipByValue<float> op;
        op.Init(x, clip_value_min, clip_value_max, y, tilingData);
        op.Process();
    }
    // 出口等待最后一笔 GM 写回完成后再退出标量段
    // （固定直线段内已建立 MTE2 -> V -> MTE3 序；通用循环最后一拍由入口本事件对覆盖）
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsClipByValue::EV_MTE3_S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsClipByValue::EV_MTE3_S);
}
