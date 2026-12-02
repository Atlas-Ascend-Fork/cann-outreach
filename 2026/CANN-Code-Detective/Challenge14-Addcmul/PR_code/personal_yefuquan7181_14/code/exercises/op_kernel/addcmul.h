/*!
 * \file addcmul.h
 * \brief Addcmul kernel class definition.
 *
 *   y = input + value * x1 * x2
 *
 * Three VECIN queues and one VECOUT queue; the compound Mul/Mul/Add
 * is computed in float32 (fp16 inputs are cast up and rounded back once).
 */

#ifndef ADDCMUL_H
#define ADDCMUL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float ADDCMUL_DEFAULT_VALUE = 1.0f;

template <typename T>
class Addcmul {
public:
    __aicore__ inline Addcmul() {}
    __aicore__ inline void Process();

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* tilingData);

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    // three input queues + one output queue
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> queueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    // scratch buffers used by the compound computation
    TBuf<TPosition::VECCALC> calcBuf;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> x1GM;
    GlobalTensor<T> x2GM;
    GlobalTensor<T> yGM;

    int64_t totalNum_ = 0;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int64_t offset_ = 0;
    int64_t myCount_ = 0;
    float value_ = ADDCMUL_DEFAULT_VALUE;
};

template <typename T>
__aicore__ inline void Addcmul<T>::Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                        const AddcmulTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    value_ = tilingData->value;

    // empty tensor: dispatch nothing, so Process() spins idle and no copy is issued
    if (totalNum_ <= 0) {
        myCount_ = 0;
        return;
    }

    // degenerate tiling guards (totalNum_ > 0 here, so no element is ever invented)
    if (blockLength_ < 1) {
        blockLength_ = totalNum_;
    }
    if (ubLength_ < 1) {
        ubLength_ = 1;
    }
    if (ubLength_ > blockLength_) {
        ubLength_ = blockLength_;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    offset_ = blockIdx * blockLength_;
    myCount_ = totalNum_ - offset_;
    if (myCount_ > blockLength_) {
        myCount_ = blockLength_;
    }
    if (myCount_ < 0) {
        myCount_ = 0;
    }

    inputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input), static_cast<uint32_t>(totalNum_));
    x1GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1), static_cast<uint32_t>(totalNum_));
    x2GM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2), static_cast<uint32_t>(totalNum_));
    yGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint32_t>(totalNum_));

    // 32B alignment: DataCopyPad pads the tail of every tile, so each queue slot
    // must be rounded up to a 32B multiple, otherwise the tail padding of the last
    // tile writes past this slot into the neighbouring buffer.
    const uint32_t elemBytes = static_cast<uint32_t>(sizeof(T));
    const int64_t rawSlotBytes = ubLength_ * static_cast<int64_t>(elemBytes);
    const uint32_t slotBytes = static_cast<uint32_t>(((rawSlotBytes + 31) / 32) * 32);

    pipe.InitBuffer(inputQueue, BUFFER_NUM, slotBytes);
    pipe.InitBuffer(queueX1, BUFFER_NUM, slotBytes);
    pipe.InitBuffer(queueX2, BUFFER_NUM, slotBytes);
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, slotBytes);

    // float32 scratch: 4 tiles for fp16 inputs (3 casts + 1 product),
    // 1 tile for fp32 inputs (product only); each tile 32B aligned as well
    const int64_t rawTileBytes = ubLength_ * static_cast<int64_t>(sizeof(float));
    const uint32_t tileBytes = static_cast<uint32_t>(((rawTileBytes + 31) / 32) * 32);
    if constexpr (sizeof(T) == 2) {
        pipe.InitBuffer(calcBuf, static_cast<uint32_t>(tileBytes * 4));
    } else {
        pipe.InitBuffer(calcBuf, tileBytes);
    }
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    const uint32_t bytes = static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T)));
    DataCopyExtParams copyParams{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};

    LocalTensor<T> a = inputQueue.AllocTensor<T>();
    DataCopyPad(a, inputGM[offset_ + progress], copyParams, padParams);
    inputQueue.EnQue<T>(a);

    LocalTensor<T> b = queueX1.AllocTensor<T>();
    DataCopyPad(b, x1GM[offset_ + progress], copyParams, padParams);
    queueX1.EnQue<T>(b);

    LocalTensor<T> c = queueX2.AllocTensor<T>();
    DataCopyPad(c, x2GM[offset_ + progress], copyParams, padParams);
    queueX2.EnQue<T>(c);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Compute(int64_t currentNum)
{
    const int32_t cnt = static_cast<int32_t>(currentNum);

    LocalTensor<T> a = inputQueue.DeQue<T>();
    LocalTensor<T> b = queueX1.DeQue<T>();
    LocalTensor<T> c = queueX2.DeQue<T>();
    LocalTensor<T> y = outputQueueY.AllocTensor<T>();

    auto scratch = calcBuf.Get<float>();
    if constexpr (sizeof(T) == 2) {
        // fp16 path: promote to fp32, one single rounding back to fp16
        LocalTensor<float> fa = scratch[0];
        LocalTensor<float> fb = scratch[ubLength_];
        LocalTensor<float> fc = scratch[ubLength_ * 2];
        LocalTensor<float> ft = scratch[ubLength_ * 3];
        Cast(fa, a, RoundMode::CAST_NONE, cnt);
        Cast(fb, b, RoundMode::CAST_NONE, cnt);
        Cast(fc, c, RoundMode::CAST_NONE, cnt);
        Mul(ft, fb, fc, cnt);
        Muls(ft, ft, value_, cnt);
        Add(fa, fa, ft, cnt);
        Cast(y, fa, RoundMode::CAST_NONE, cnt);
    } else {
        // fp32 path: product in scratch, then in-place accumulate
        LocalTensor<float> fa = a.template ReinterpretCast<float>();
        LocalTensor<float> fb = b.template ReinterpretCast<float>();
        LocalTensor<float> fc = c.template ReinterpretCast<float>();
        LocalTensor<float> fy = y.template ReinterpretCast<float>();
        LocalTensor<float> ft = scratch;
        Mul(ft, fb, fc, cnt);
        Muls(ft, ft, value_, cnt);
        Add(fy, fa, ft, cnt);
    }

    inputQueue.FreeTensor(a);
    queueX1.FreeTensor(b);
    queueX2.FreeTensor(c);
    outputQueueY.EnQue<T>(y);
}

template <typename T>
__aicore__ inline void Addcmul<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> y = outputQueueY.DeQue<T>();
    DataCopyExtParams outParams{1, static_cast<uint32_t>(currentNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPad(yGM[offset_ + progress], y, outParams);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void Addcmul<T>::Process()
{
    for (int64_t r = 0; r < myCount_; r += ubLength_) {
        int64_t cur = myCount_ - r;
        if (cur > ubLength_) {
            cur = ubLength_;
        }
        CopyIn(r, cur);
        Compute(cur);
        CopyOut(r, cur);
    }
}

} // namespace NsAddcmul
#endif // ADDCMUL_H
