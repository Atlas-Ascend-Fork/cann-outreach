/*!
 * \file less_equal.h
 * \brief Vector LessEqual: Compare -> Select half 0/1 -> Cast byte bool.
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
using LessEqualConfig::TILE_ALIGN_ELEMENTS;

template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
    TBuf<QuePosition::VECCALC> maskBuffer;
    TBuf<QuePosition::VECCALC> onesBuffer;
    TBuf<QuePosition::VECCALC> selectedBuffer;
    GlobalTensor<T> inputGMX1;
    GlobalTensor<T> inputGMX2;
    GlobalTensor<uint8_t> outputGMY;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void LessEqual<T>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
    const LessEqualTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    if (tilingData == nullptr) {
        AscendC::Trap(); // Report a malformed invocation without allocating a dump buffer.
        return;
    }
    if (tilingData->totalNum < 0 || tilingData->blockFactor <= 0 ||
        tilingData->blockFactor % LessEqualConfig::DATA_BLOCK_BYTES != 0 || tilingData->ubFactor <= 0 ||
        tilingData->ubFactor > LessEqualConfig::MAX_TILE_ELEMENTS ||
        tilingData->ubFactor % TILE_ALIGN_ELEMENTS != 0) {
        // Do not clamp a malformed blockFactor: that would change inter-core GM offsets.
        AscendC::Trap();
        return;
    }
    // Empty tensors and idle cores are valid, unlike malformed tiling above.
    if (tilingData->totalNum == 0) {
        return;
    }
    if (static_cast<int64_t>(GetBlockIdx()) > (tilingData->totalNum - 1) / tilingData->blockFactor) {
        return;
    }
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX1.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
    inputGMX2.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX1, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueX2, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_);
    pipe.InitBuffer(maskBuffer, ubLength_ / 8);
    pipe.InitBuffer(onesBuffer, ubLength_ * sizeof(half));
    pipe.InitBuffer(selectedBuffer, ubLength_ * sizeof(half));
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> x1 = inputQueueX1.AllocTensor<T>();
    LocalTensor<T> x2 = inputQueueX2.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(x1, inputGMX1[progress], params, padding);
    DataCopyPad(x2, inputGMX2[progress], params, padding);
    inputQueueX1.EnQue(x1);
    inputQueueX2.EnQue(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> x1 = inputQueueX1.DeQue<T>();
    LocalTensor<T> x2 = inputQueueX2.DeQue<T>();
    LocalTensor<uint8_t> y = outputQueueY.AllocTensor<uint8_t>();
    LocalTensor<uint8_t> mask = maskBuffer.Get<uint8_t>();
    LocalTensor<half> ones = onesBuffer.Get<half>();
    LocalTensor<half> selected = selectedBuffer.Get<half>();
    const uint32_t count = static_cast<uint32_t>(
        (currentNum + TILE_ALIGN_ELEMENTS - 1) / TILE_ALIGN_ELEMENTS * TILE_ALIGN_ELEMENTS);
    // DMA pads the final 32-byte block. After DeQue synchronizes MTE2 -> V,
    // initialize the rest of the aligned Compare tile without touching GM.
    constexpr uint32_t blockElements = LessEqualConfig::DATA_BLOCK_BYTES / sizeof(T);
    const uint32_t copied = (static_cast<uint32_t>(currentNum) + blockElements - 1) /
        blockElements * blockElements;
    if (copied < count) {
        Duplicate(x1[copied], static_cast<T>(0), count - copied);
        Duplicate(x2[copied], static_cast<T>(0), count - copied);
    }
    Compare(mask, x1, x2, CMPMODE::LE, count);
    // The packed mask is linear for both input dtypes. Expand its bits using
    // exactly representable half constants, then store one 0/1 byte per value.
    Duplicate(ones, static_cast<half>(1), count);
    Select(selected, mask, ones, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Cast(y, selected, RoundMode::CAST_NONE, count);
    outputQueueY.EnQue(y);
    inputQueueX1.FreeTensor(x1);
    inputQueueX2.FreeTensor(x2);
}

template <typename T>
__aicore__ inline void LessEqual<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<uint8_t> y = outputQueueY.DeQue<uint8_t>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum), 0, 0, 0};
    DataCopyPad(outputGMY[progress], y, params);
    outputQueueY.FreeTensor(y);
}

template <typename T>
__aicore__ inline void LessEqual<T>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    for (int64_t offset = 0; offset < blockLength_;) {
        const int64_t remaining = blockLength_ - offset;
        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
        offset += currentNum;
    }
}
} // namespace NsLessEqual
#endif
