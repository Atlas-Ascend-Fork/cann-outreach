/*!
 * \file abs.h
 * \brief Abs 算子 kernel 类定义
 */

#ifndef ABS_H
#define ABS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "abs_tiling_data.h"
#include "abs_tiling_key.h"

namespace NsAbs {

using namespace AscendC;

// 单缓冲 + 手工 event 同步：
// 每个核只做「一次大块搬运 -> 一次 Abs -> 一次大块搬回」，避免小块多次搬运的同步开销。
template <typename DT_X>
class AbsImpl {
public:
    __aicore__ inline AbsImpl() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void RunOne(int64_t offset, int32_t currentNum);

private:
    static constexpr int32_t ALIGN_NUM = 32 / sizeof(DT_X); // 32B 对齐对应的元素数

    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf;

    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> outputGMY;

    int64_t totalNum_ = 0;    // 总元素数
    int32_t blockLength_ = 0; // 本核负责的元素数
    int64_t blockOffset_ = 0; // 本核在全局张量中的起始偏移
    int32_t ubLength_ = 0;    // 单次 UB 处理的元素数
};

template <typename DT_X>
__aicore__ inline void AbsImpl<DT_X>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + blockOffset_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + blockOffset_);
    pipe.InitBuffer(inBuf, static_cast<uint32_t>(ubLength_) * sizeof(DT_X));
}

template <typename DT_X>
__aicore__ inline void AbsImpl<DT_X>::RunOne(int64_t offset, int32_t currentNum)
{
    LocalTensor<DT_X> inLocal = inBuf.Get<DT_X>();
    if (currentNum % ALIGN_NUM == 0) {
        // 32B 对齐时用普通 DataCopy，效率最高
        DataCopy(inLocal, inputGMX[offset], currentNum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Abs(inLocal, inLocal, currentNum);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputGMY[offset], inLocal, currentNum);
        return;
    }
    // 尾块不足 32B 对齐时用 DataCopyPad 保证不越界
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(DT_X)), 0, 0, 0};
    DataCopyPadExtParams<DT_X> padParams{false, 0, 0, 0};
    DataCopyPad(inLocal, inputGMX[offset], copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Abs(inLocal, inLocal, currentNum);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(outputGMY[offset], inLocal, copyParams);
}

template <typename DT_X>
__aicore__ inline void AbsImpl<DT_X>::Process()
{
    // 本核实际处理范围：末核按剩余元素截断，越界核直接返回
    int64_t count = totalNum_ - blockOffset_;
    if (count > blockLength_) {
        count = blockLength_;
    }
    if (count <= 0) {
        return;
    }
    if (count <= ubLength_) {
        // 常规场景（8×2048）：本核数据一次搬完，仅 1 次 DataCopy + 1 次 Abs + 1 次 DataCopy
        RunOne(0, static_cast<int32_t>(count));
        return;
    }
    int64_t offset = 0;
    while (offset < count) {
        if (offset > 0) {
            // 复用同一块 UB，需等待上一次搬出完成
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        const int64_t remain = count - offset;
        const int32_t currentNum = remain < ubLength_ ? static_cast<int32_t>(remain) : ubLength_;
        RunOne(offset, currentNum);
        offset += currentNum;
    }
}

} // namespace NsAbs
#endif // ABS_H