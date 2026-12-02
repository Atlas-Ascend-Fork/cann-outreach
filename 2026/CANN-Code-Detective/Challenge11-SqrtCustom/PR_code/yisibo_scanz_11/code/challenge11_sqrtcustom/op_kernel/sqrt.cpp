/*!
 * \file sqrt.cpp
 * \brief Sqrt 算子 kernel 入口（静态 Tensor 编程）
 */

#include "sqrt.h"

enum class SqrtTilingKey : uint32_t
{
    TILING_KEY_SQRT_MODE_0 = 0, // fp16
    TILING_KEY_SQRT_MODE_1 = 1, // fp32
};

template <uint32_t schMode>
__global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SqrtTilingData);

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ SqrtTilingData* tilingData =
        reinterpret_cast<const __gm__ SqrtTilingData*>(tiling);
    if (tilingData->totalLength == 0U) {
        return;
    }

    AscendC::InitSocState();
    // v2：题面 (8,2048)=16384 走 8核×2048 固定直线快路径（host 同步下发 8 核 × blockFactor 2048）
    constexpr uint64_t kFixedTotal = 16384U;
    constexpr uint64_t kFixedFactor = 2048U;
    // 运行时守卫：实际启动核数必须等于快路径假设的 kFixedTotal/kFixedFactor=8，
    // 否则（运行时 blockDim 被裁剪、UT 单核启动等）回落 SqrtOp 通用路径，避免静默漏算
    const bool isFixed = (tilingData->totalLength == kFixedTotal) &&
                         (tilingData->blockFactor == kFixedFactor) &&
                         (static_cast<uint64_t>(AscendC::GetBlockNum()) == (kFixedTotal / kFixedFactor));
    if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_MODE_0)) {
        if (isFixed) {
            NsSqrt::RunFixed2048<half>(x, y);
            // 等最后一笔 GM 写回完成再退出标量段（快路径自身已建立 MTE2->V->MTE3 序）
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsSqrt::EV_MTE3_S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsSqrt::EV_MTE3_S);
        } else {
            NsSqrt::SqrtOp<half> op;
            op.Init(x, y, tilingData);
            op.Process();
        }
    }
    if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_MODE_1)) {
        if (isFixed) {
            NsSqrt::RunFixed2048<float>(x, y);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsSqrt::EV_MTE3_S);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsSqrt::EV_MTE3_S);
        } else {
            NsSqrt::SqrtOp<float> op;
            op.Init(x, y, tilingData);
            op.Process();
        }
    }
}
