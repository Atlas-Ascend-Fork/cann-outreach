/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 *
 * 计算公式：y = max(min(x, clip_value_max), clip_value_min)
 */

#ifndef CLIP_BY_VALUE_H
#define CLIP_BY_VALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t BUFFER_NUM = 4;

template <typename T>
__aicore__ inline void CopyGmToUb(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count)
{
    if ((count * sizeof(T)) % UB_BLOCK_BYTES == 0) {
        DataCopy(dst, src, count);
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyUbToGm(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count)
{
    if ((count * sizeof(T)) % UB_BLOCK_BYTES == 0) {
        DataCopy(dst, src, count);
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, copyParams);
}

template <typename DT_X>
class ClipByValue {
public:
    __aicore__ inline ClipByValue() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clipValueMin, GM_ADDR clipValueMax, GM_ADDR y,
                                const ClipByValueTilingData* tilingData)
    {
        this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
        const uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        this->tileNum = tilingData->tileNum;
        if (this->tileNum == 0) {
            this->tileNum = 1;
        }

        const uint32_t elemAlign = UB_BLOCK_BYTES / sizeof(DT_X);
        uint64_t tileLength = (static_cast<uint64_t>(this->blockLength) + this->tileNum - 1) / this->tileNum;
        tileLength = (tileLength + elemAlign - 1) / elemAlign * elemAlign;
        if (tileLength == 0) {
            tileLength = elemAlign;
        }
        this->tileLength = static_cast<uint32_t>(tileLength);

        const uint64_t offset = static_cast<uint64_t>(this->blockLength) * blockIdx;
        inputGMX.SetGlobalBuffer((__gm__ DT_X*)x + offset, this->blockLength);
        inputGMMin.SetGlobalBuffer((__gm__ DT_X*)clipValueMin + offset, this->blockLength);
        inputGMMax.SetGlobalBuffer((__gm__ DT_X*)clipValueMax + offset, this->blockLength);
        outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + offset, this->blockLength);

        pipe.InitBuffer(ubBuf, BUFFER_NUM * this->tileLength * sizeof(DT_X));
    }

    __aicore__ inline void Process()
    {
        if (this->blockLength == 0 || this->tileLength == 0) {
            return;
        }
        for (uint32_t i = 0; i < this->tileNum; i++) {
            const uint64_t progress64 = static_cast<uint64_t>(i) * this->tileLength;
            if (progress64 >= this->blockLength) {
                break;
            }
            const uint32_t progress = static_cast<uint32_t>(progress64);
            uint32_t currentNum = this->blockLength - progress;
            if (currentNum > this->tileLength) {
                currentNum = this->tileLength;
            }
            CopyIn(progress, currentNum);
            Compute(currentNum);
            CopyOut(progress, currentNum);
            if (this->tileNum > 1) {
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline LocalTensor<DT_X> GetX() { return ubBuf.Get<DT_X>(); }
    __aicore__ inline LocalTensor<DT_X> GetMin() { return ubBuf.Get<DT_X>()[this->tileLength]; }
    __aicore__ inline LocalTensor<DT_X> GetMax() { return ubBuf.Get<DT_X>()[2 * this->tileLength]; }
    __aicore__ inline LocalTensor<DT_X> GetY() { return ubBuf.Get<DT_X>()[3 * this->tileLength]; }

    __aicore__ inline void CopyIn(uint32_t progress, uint32_t currentNum)
    {
        LocalTensor<DT_X> xLocal = GetX();
        LocalTensor<DT_X> minLocal = GetMin();
        LocalTensor<DT_X> maxLocal = GetMax();
        CopyGmToUb(xLocal, inputGMX[progress], currentNum);
        CopyGmToUb(minLocal, inputGMMin[progress], currentNum);
        CopyGmToUb(maxLocal, inputGMMax[progress], currentNum);
        event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
    }

    __aicore__ inline void Compute(uint32_t currentNum)
    {
        LocalTensor<DT_X> xLocal = GetX();
        LocalTensor<DT_X> minLocal = GetMin();
        LocalTensor<DT_X> maxLocal = GetMax();
        LocalTensor<DT_X> yLocal = GetY();
        AscendC::Min(yLocal, xLocal, maxLocal, currentNum);
        AscendC::Max(yLocal, yLocal, minLocal, currentNum);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t currentNum)
    {
        LocalTensor<DT_X> yLocal = GetY();
        event_t eventId = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        CopyUbToGm(outputGMY[progress], yLocal, currentNum);
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    GlobalTensor<DT_X> inputGMX;
    GlobalTensor<DT_X> inputGMMin;
    GlobalTensor<DT_X> inputGMMax;
    GlobalTensor<DT_X> outputGMY;
    uint32_t blockLength;
    uint32_t tileNum;
    uint32_t tileLength;
};

} // namespace NsClipByValue
#endif // CLIP_BY_VALUE_H
