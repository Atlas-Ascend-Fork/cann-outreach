/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口（平台模板 UINT schMode 签名）
 *
 * schMode==MODE_0 走 half(fp16) 实例、schMode==MODE_1 走 float(fp32) 实例，
 * 与 host 侧 silu_tiling.cpp 的 dtype→key 映射一致
 * （同款先例：C13 leakyrelu / C16 clipbyvalue 平台模板 op_kernel 入口派发写法）。
 * tiling 标量字段直接从 GM 读取（C13 判机赢家同款），免 GM->UB 结构拷贝
 * 与 GET_TILING_DATA_WITH_STRUCT 的 PIPE_ALL 屏障。
 * 16384=8核x2048 固定直线快路径由 silu.h 内运行时判据进入。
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SiluTilingData);

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ SiluTilingData* tilingData =
        reinterpret_cast<const __gm__ SiluTilingData*>(tiling);
    if (tilingData->totalNum == 0) {
        return;
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_0)) {
        NsSilu::Silu<half> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SiluTilingKey::TILING_KEY_SILU_MODE_1)) {
        NsSilu::Silu<float> op;
        op.Init(x, y, tilingData);
        op.Process();
    }
    // 出口等待最后一笔 GM 写回完成后再退出标量段
    // （固定直线段内已建立 MTE2 -> V -> MTE3 序；通用循环最后一拍由入口本事件对覆盖）
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsSilu::EV_MTE3_S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsSilu::EV_MTE3_S);
}
