/*!
 * \file tanh.h
 * \brief Tanh kernel using direct vector intrinsics and round-robin tiles.
 */

#ifndef TANH_H
#define TANH_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_tiling_data.h"
#include "tanh_tiling_key.h"

namespace NsTanh {

using namespace AscendC;

constexpr int32_t QUEUE_DEPTH = 2;
constexpr int64_t ALIGN_BYTES = 32;

template <typename T>
class Tanh {
public:
    __aicore__ inline Tanh() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t start, int64_t count);
    __aicore__ inline void Compute(int64_t count);
    __aicore__ inline void CopyOut(int64_t start, int64_t count);

    TPipe pipe_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> inputQueue_;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> outputQueue_;

    GlobalTensor<T> input_;
    GlobalTensor<T> output_;

    int64_t totalNum_ = 0;
    int64_t tileLength_ = 0;
    int64_t tileCount_ = 0;
};

template <typename T>
__aicore__ inline void Tanh<T>::Init(GM_ADDR x, GM_ADDR y, const TanhTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    tileLength_ = tilingData->tileLength;
    tileCount_ = tilingData->tileCount;
    if (totalNum_ <= 0 || tileLength_ <= 0 || tileCount_ <= 0) {
        return;
    }

    input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum_);
    output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum_);

    const int64_t typeBytes = static_cast<int64_t>(sizeof(T));
    const int64_t queueBytes =
        (tileLength_ * typeBytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    pipe_.InitBuffer(inputQueue_, QUEUE_DEPTH, static_cast<uint32_t>(queueBytes));
    pipe_.InitBuffer(outputQueue_, QUEUE_DEPTH, static_cast<uint32_t>(queueBytes));
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyIn(int64_t start, int64_t count)
{
    LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();
    DataCopyExtParams copyParams{
        1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{};
    DataCopyPad(inputLocal, input_[start], copyParams, padParams);
    inputQueue_.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Compute(int64_t count)
{
    LocalTensor<T> inputLocal = inputQueue_.DeQue<T>();
    LocalTensor<T> outputLocal = outputQueue_.AllocTensor<T>();

    AscendC::Tanh<T>(outputLocal, inputLocal, static_cast<uint32_t>(count));

    outputQueue_.EnQue(outputLocal);
    inputQueue_.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::CopyOut(int64_t start, int64_t count)
{
    LocalTensor<T> outputLocal = outputQueue_.DeQue<T>();
    DataCopyExtParams copyParams{
        1, static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(output_[start], outputLocal, copyParams);
    outputQueue_.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Tanh<T>::Process()
{
    if (totalNum_ <= 0 || tileLength_ <= 0 || tileCount_ <= 0) {
        return;
    }

    const int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
    for (int64_t tile = static_cast<int64_t>(AscendC::GetBlockIdx());
         tile < tileCount_;
         tile += blockNum) {
        const int64_t start = tile * tileLength_;
        int64_t count = totalNum_ - start;
        if (count > tileLength_) {
            count = tileLength_;
        }
        CopyIn(start, count);
        Compute(count);
        CopyOut(start, count);
    }
}

} // namespace NsTanh

#endif // TANH_H
