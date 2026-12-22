/*!
 * \file clip_by_value.h
 * \brief ClipByValue 算子 kernel 类定义
 */

#ifndef CLIPBYVALUE_H
#define CLIPBYVALUE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "clip_by_value_tiling_data.h"
#include "clip_by_value_tiling_key.h"

namespace NsClipByValue {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ClipByValue {
public:
    __aicore__ inline ClipByValue(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> qX, qMax, qMin;
    TQue<QuePosition::VECOUT, BUFFER_NUM> qY;

    GlobalTensor<T> gmX, gmY, gmMax, gmMin;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    auto start = blockLength_ * GetBlockIdx();
    gmX.SetGlobalBuffer((__gm__ T*)x + start, blockLength_);
    gmY.SetGlobalBuffer((__gm__ T*)y + start, blockLength_);
    gmMin.SetGlobalBuffer((__gm__ T*)clip_value_min + start, blockLength_);
    gmMax.SetGlobalBuffer((__gm__ T*)clip_value_max + start, blockLength_);
    // 
    pipe.InitBuffer(qX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(qY, BUFFER_NUM, ubLength_ * sizeof(T));
    // 
    pipe.InitBuffer(qMax, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(qMin, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
    auto localX = qX.AllocTensor<T>();
    auto localMin = qMin.AllocTensor<T>();
    auto localMax = qMax.AllocTensor<T>();
    DataCopy(localX, gmX[progress], currentNum);
    DataCopy(localMin, gmMin[progress], currentNum);
    DataCopy(localMax, gmMax[progress], currentNum);
    qX.EnQue(localX);
    qMin.EnQue(localMin);
    qMax.EnQue(localMax);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
    auto localX = qX.DeQue<T>();
    auto localY = qY.AllocTensor<T>();
    auto localMin = qMin.DeQue<T>();
    auto localMax = qMax.DeQue<T>();
    // localY = localX;
    AscendC::Max(localY, localX, localMin, currentNum);
    AscendC::Min(localY, localY, localMax, currentNum);
    qY.EnQue(localY);
    qX.FreeTensor(localX);
    qMin.FreeTensor(localMin);
    qMax.FreeTensor(localMax);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
    auto localY = qY.DeQue<T>();
    DataCopy(gmY[progress], localY, currentNum);
    qY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void ClipByValue<T>::Process()
{
    // TODO: 实现 Process 逻辑
    for(int64_t i = 0; i < blockLength_; i += ubLength_) {
        auto currentNum = i + ubLength_ >= blockLength_ ? blockLength_ - i : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsClipByValue
#endif // CLIPBYVALUE_H
