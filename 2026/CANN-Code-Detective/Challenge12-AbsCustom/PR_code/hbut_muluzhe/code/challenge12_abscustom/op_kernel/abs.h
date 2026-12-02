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

template <typename T>
class Abs {
public:
    __aicore__ inline Abs(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void RunOne(int64_t offset, int32_t currentNum);

private:
    static constexpr int32_t ALIGN_NUM = 32 / sizeof(T);

    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t totalNum_ = 0;
    int32_t blockLength_ = 0;
    int64_t blockOffset_ = 0;
    int32_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + blockOffset_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + blockOffset_);
    pipe.InitBuffer(inBuf, static_cast<uint32_t>(ubLength_) * sizeof(T));
}

template <typename T>
__aicore__ inline void Abs<T>::RunOne(int64_t offset, int32_t currentNum)
{
    LocalTensor<T> inLocal = inBuf.Get<T>();
    if (currentNum % ALIGN_NUM == 0) {
        DataCopy(inLocal, inputGMX[offset], currentNum);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Abs(inLocal, inLocal, currentNum);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outputGMY[offset], inLocal, currentNum);
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(inLocal, inputGMX[offset], copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Abs(inLocal, inLocal, currentNum);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyPad(outputGMY[offset], inLocal, copyParams);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    int64_t count = totalNum_ - blockOffset_;
    if (count > blockLength_) {
        count = blockLength_;
    }
    if (count <= 0) {
        return;
    }
    if (count <= ubLength_) {
        RunOne(0, static_cast<int32_t>(count));
        return;
    }
    int64_t offset = 0;
    while (offset < count) {
        if (offset > 0) {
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
