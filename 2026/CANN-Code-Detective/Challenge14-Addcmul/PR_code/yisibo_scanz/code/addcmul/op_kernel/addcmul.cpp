/*!
 * \file addcmul.cpp
 * \brief Addcmul 算子 kernel 入口（静态 Tensor 编程 + 运行时固定路径判据）
 *
 * tiling key 只做 dtype 分派（0=fp16，1=fp32，GET_TPL_TILING_KEY 即原值）；
 * 16384=8核x2048 固定直线快路径由 kernel 内判据 totalNum==16384 && blockFactor==2048
 * 进入，与 host 下发的固定 tiling（blockDim=8）自然对齐。
 */

#include "addcmul.h"

enum class AddcmulTilingKey : uint32_t
{
    TILING_KEY_ADDCMUL_MODE_0 = 0, // fp16
    TILING_KEY_ADDCMUL_MODE_1 = 1, // fp32
};

template <uint32_t schMode>
__global__ __aicore__ void addcmul(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AddcmulTilingData);

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ AddcmulTilingData* tilingData =
        reinterpret_cast<const __gm__ AddcmulTilingData*>(tiling);
    if (tilingData->totalNum == 0U) {
        return;
    }

    AscendC::InitSocState();
    if constexpr (schMode == static_cast<uint32_t>(AddcmulTilingKey::TILING_KEY_ADDCMUL_MODE_0)) {
        NsAddcmul::RunAddcmul<half>(input, x1, x2, y, tilingData);
    }
    if constexpr (schMode == static_cast<uint32_t>(AddcmulTilingKey::TILING_KEY_ADDCMUL_MODE_1)) {
        NsAddcmul::RunAddcmul<float>(input, x1, x2, y, tilingData);
    }
    // 出口等待最后一笔 GM 写回完成后再退出标量段
    // （固定直线段内已建立 MTE2 -> V -> MTE3 序；通用循环最后一拍由循环内事件对覆盖）
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsAddcmul::EV_MTE3_S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsAddcmul::EV_MTE3_S);
}
