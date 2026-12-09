/*!
 * \file less_equal.h
 * \brief LessEqual kernel: Compare -> mask -> Select(half 1/0) -> Cast(uint8 bool)
 */

#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

__aicore__ inline int64_t AlignUpInt(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
class LessEqual {
public:
    __aicore__ inline LessEqual() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY_;
    TBuf<QuePosition::VECCALC> maskBuffer_;
    TBuf<QuePosition::VECCALC> oneBuffer_;
    TBuf<QuePosition::VECCALC> selectedBuffer_;

    GlobalTensor<T> inputGMX1_;
    GlobalTensor<T> inputGMX2_;
    GlobalTensor<uint8_t> outputGMY_;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                          const LessEqualTilingData* tilingData)
{
    if (tilingData == nullptr) {
        AscendC::Trap();
        return;
    }
    const int64_t totalNum = tilingData->totalNum;
    // Malformed tiling must fail loudly: silently clamping blockFactor would
    // shift every core's GM offset and corrupt unrelated elements.
    if (totalNum < 0 || tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0 ||
        tilingData->ubFactor % LESSEQUAL_TILE_ALIGN_ELEMENTS != 0) {
        AscendC::Trap();
        return;
    }
    if (totalNum == 0) {
        return; // empty tensor: nothing to do on any core
    }
    const int64_t coreOffset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (coreOffset >= totalNum) {
        return; // fewer elements than cores: this core is idle
    }
    const int64_t remaining = totalNum - coreOffset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;

    inputGMX1_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + coreOffset, blockLength_);
    inputGMX2_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + coreOffset, blockLength_);
    outputGMY_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + coreOffset, blockLength_);

    pipe_.InitBuffer(inputQueueX1_, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe_.InitBuffer(inputQueueX2_, BUFFER_NUM, static_cast<uint32_t>(ubLength_ * sizeof(T)));
    pipe_.InitBuffer(outputQueueY_, BUFFER_NUM, static_cast<uint32_t>(ubLength_));
    const int64_t maskBytes = AlignUpInt(ubLength_ / 8, 32);
    pipe_.InitBuffer(maskBuffer_, static_cast<uint32_t>(maskBytes));
    pipe_.InitBuffer(oneBuffer_, static_cast<uint32_t>(ubLength_ * sizeof(half)));
    pipe_.InitBuffer(selectedBuffer_, static_cast<uint32_t>(ubLength_ * sizeof(half)));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1 = inputQueueX1_.AllocTensor<T>();
    LocalTensor<T> x2 = inputQueueX2_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(x1, inputGMX1_[progress], copyParams, padParams);
    DataCopyPad(x2, inputGMX2_[progress], copyParams, padParams);
    inputQueueX1_.EnQue(x1);
    inputQueueX2_.EnQue(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1 = inputQueueX1_.DeQue<T>();
    LocalTensor<T> x2 = inputQueueX2_.DeQue<T>();
    LocalTensor<uint8_t> y = outputQueueY_.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> mask = maskBuffer_.Get<uint8_t>();
    LocalTensor<half> ones = oneBuffer_.Get<half>();
    LocalTensor<half> selected = selectedBuffer_.Get<half>();

    // Compare/Select are one 256B repeat granular instructions; align the
    // compute length to a whole repeat. CopyIn pads the tile tail with zeros,
    // so the padded elements compare as 0 <= 0 -> 1 and stay inside UB;
    // CopyOut still writes exactly currentNum bytes to GM.
    const int64_t alignElements = static_cast<int64_t>(256) / static_cast<int64_t>(sizeof(T));
    const uint32_t count = static_cast<uint32_t>(AlignUpInt(currentNum, alignElements));

    Compare(mask, x1, x2, CMPMODE::LE, count);
    Duplicate(ones, static_cast<half>(1.0f), count);
    Select(selected, mask, ones, static_cast<half>(0.0f), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(y, selected, RoundMode::CAST_NONE, count);

    outputQueueY_.EnQue(y);
    inputQueueX1_.FreeTensor(x1);
    inputQueueX2_.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> y = outputQueueY_.DeQue<uint8_t>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
    DataCopyPad(outputGMY_[progress], y, copyParams);
    outputQueueY_.FreeTensor(y);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t progress = 0; progress < blockLength_;) {
        const int64_t remaining = blockLength_ - progress;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(progress, currentNum);
        Compute(currentNum);
        CopyOut(progress, currentNum);
        progress += currentNum;
    }
}

} // namespace NsLessEqual
#endif // LESSEQUAL_H
