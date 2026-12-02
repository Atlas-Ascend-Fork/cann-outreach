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

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Abs {
public:
    __aicore__ inline Abs(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// Each core processes a contiguous aligned partition.
template <typename T>
__aicore__ inline void Abs<T>::Init(GM_ADDR x, GM_ADDR y, const AbsTilingData* tilingData)
{
    const int64_t offset = GetBlockIdx() * tilingData->blockFactor;
    blockLength_ = tilingData->totalNum - offset;
    if (blockLength_ > tilingData->blockFactor) blockLength_ = tilingData->blockFactor;
    if (blockLength_ < 0) blockLength_ = 0;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Abs<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.AllocTensor<T>();
    if ((currentNum * sizeof(T)) % 32 == 0) {
        DataCopy(localX, inputGMX[progress], currentNum);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padding{false, 0, 0, 0};
        DataCopyPad(localX, inputGMX[progress], params, padding);
    }
    inputQueueX.EnQue(localX);
}

template <typename T>
__aicore__ inline void Abs<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> localX = inputQueueX.DeQue<T>();
    LocalTensor<T> localY = outputQueueY.AllocTensor<T>();
    AscendC::Abs(localY, localX, currentNum);
    outputQueueY.EnQue(localY);
    inputQueueX.FreeTensor(localX);
}

template <typename T>
__aicore__ inline void Abs<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> localY = outputQueueY.DeQue<T>();
    if ((currentNum * sizeof(T)) % 32 == 0) {
        DataCopy(outputGMY[progress], localY, currentNum);
    } else {
        DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[progress], localY, params);
    }
    outputQueueY.FreeTensor(localY);
}

template <typename T>
__aicore__ inline void Abs<T>::Process()
{
    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
        int64_t count = blockLength_ - offset;
        if (count > ubLength_) count = ubLength_;
        CopyIn(offset, count);
        Compute(count);
        CopyOut(offset, count);
    }
}

} // namespace NsAbs
#endif // ABS_H
