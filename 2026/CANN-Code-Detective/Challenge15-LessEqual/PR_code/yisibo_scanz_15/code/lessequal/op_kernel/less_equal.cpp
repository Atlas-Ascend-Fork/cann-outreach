/*!
 * \file less_equal.cpp
 * \brief LessEqual 算子 kernel 入口（静态 Tensor 编程 + 运行时固定路径判据）
 *
 * tiling key 只做 dtype 分派（模板 ASCENDC_TPL_DATATYPE_DECL float/float16 →
 * key 0/1）；16384=8核x2048 固定直线快路径由 kernel 内判据
 * totalNum==16384 && blockFactor==4096 进入，与 host 下发的固定 tiling（blockDim=4）
 * 自然对齐。
 */

#include "less_equal.h"

template <typename DT_X>
__global__ __aicore__ void less_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LessEqualTilingData);

    // 直接从 GM 读取 tiling 标量字段，免 GM->UB 结构拷贝与 PIPE_ALL 屏障
    const __gm__ LessEqualTilingData* tilingData =
        reinterpret_cast<const __gm__ LessEqualTilingData*>(tiling);
    if (tilingData->totalNum == 0U) {
        return;
    }

    NsLessEqual::RunLessEqual<DT_X>(x1, x2, y, tilingData);
    // 出口等待最后一笔 GM 写回完成后再退出标量段
    // （固定直线段内已建立 MTE2 -> V -> MTE3 序；通用循环最后一拍由循环内事件对覆盖）
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(NsLessEqual::EV_MTE3_S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(NsLessEqual::EV_MTE3_S);
}
