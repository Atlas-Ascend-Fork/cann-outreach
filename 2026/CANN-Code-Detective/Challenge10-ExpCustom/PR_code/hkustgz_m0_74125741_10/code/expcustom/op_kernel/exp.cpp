#include "exp.h"
template <typename T, uint32_t Count>
__aicore__ inline void ExpFixed(GM_ADDR x, GM_ADDR y)
{
    AscendC::GlobalTensor<T> gx, gy;
    const uint32_t offset = AscendC::GetBlockIdx() * Count;
    gx.SetGlobalBuffer((__gm__ T*)x + offset);
    gy.SetGlobalBuffer((__gm__ T*)y + offset);
    AscendC::LocalTensor<T> data(AscendC::TPosition::VECCALC, 0, Count);
    AscendC::LocalTensor<T> out(AscendC::TPosition::VECCALC, sizeof(T) == 4 ? Count * sizeof(T) : 0, Count);
    AscendC::DataCopy(data, gx, Count);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    constexpr uint32_t lanes = 256 / sizeof(T);
    AscendC::Exp(out, data, static_cast<uint64_t>(lanes), Count / lanes, {1, 1, 8, 8});
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gy, out, Count);
}
template <uint32_t schMode>
__global__ __aicore__ void exp(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::InitSocState();
    if constexpr (schMode == 2) {
        ExpFixed<half, 2048>(x, y);
    } else if constexpr (schMode == 3) {
        ExpFixed<float, 2048>(x, y);
    } else {
        REGISTER_TILING_DEFAULT(ExpTilingData);
        GET_TILING_DATA_WITH_STRUCT(ExpTilingData, tilingData, tiling);
        if constexpr (schMode == 0) {
            NsExp::Exp<half> op;
            op.Init(x, y, &tilingData);
            op.Process();
        } else {
            NsExp::Exp<float> op;
            op.Init(x, y, &tilingData);
            op.Process();
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
