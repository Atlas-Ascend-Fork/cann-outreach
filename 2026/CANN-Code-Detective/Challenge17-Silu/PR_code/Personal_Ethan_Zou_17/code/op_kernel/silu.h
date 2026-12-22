/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include <limits>
#include "kernel_tiling/kernel_tiling.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Silu {
public:
    __aicore__ inline Silu(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR y, const SiluTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC> floatBuffer;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Silu<T>::Init(GM_ADDR input, GM_ADDR y, const SiluTilingData* tilingData)
{
    blockLength_ = 0;
    ubLength_ = 0;
    if (tilingData == nullptr) {
        AscendC::Trap();
        return;
    }
    if (tilingData->totalNum < 0 ||
        tilingData->totalNum > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(sizeof(T)) ||
        tilingData->blockFactor <= 0 ||
        tilingData->blockFactor % SiluConfig::BLOCK_ALIGN_ELEMENTS != 0 ||
        tilingData->ubFactor <= 0 || tilingData->ubFactor > SiluConfig::MAX_TILE_ELEMENTS ||
        tilingData->ubFactor % (SiluConfig::VECTOR_ALIGN_BYTES / sizeof(T)) != 0) {
        AscendC::Trap();
        return;
    }
    if (tilingData->totalNum == 0) {
        return;
    }
    // Validate the block index before multiplication, including malformed tiling input.
    if (static_cast<int64_t>(GetBlockIdx()) > (tilingData->totalNum - 1) / tilingData->blockFactor) {
        return;
    }
    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
    if (offset >= tilingData->totalNum) {
        return;
    }
    const int64_t remaining = tilingData->totalNum - offset;
    blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(input) + offset, blockLength_);
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    if constexpr (sizeof(T) == sizeof(half)) {
        pipe.InitBuffer(floatBuffer, 2 * ubLength_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.AllocTensor<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padding{true, 0, 0, static_cast<T>(0)};
    DataCopyPad(inputLocal, inputGMX[progress], params, padding);
    inputQueueX.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> inputLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> xFloat = floatBuffer.Get<float>();
        LocalTensor<float> yFloat = xFloat[ubLength_];
        // Preserve x through Sigmoid and multiply in FP32, then round only once to half.
        // All Cast endpoints and Sigmoid src/dst are disjoint.
        Cast(xFloat, inputLocal, RoundMode::CAST_NONE, count);
        AscendC::Sigmoid(yFloat, xFloat, count);
        Mul(yFloat, xFloat, yFloat, count);
        Cast(yLocal, yFloat, RoundMode::CAST_ROUND, count);
    } else {
        AscendC::Sigmoid(yLocal, inputLocal, count);
        Mul(yLocal, inputLocal, yLocal, count);
    }
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopyExtParams params{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, params);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Silu<T>::Process()
{
    if (ubLength_ <= 0 || blockLength_ <= 0) {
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

} // namespace NsSilu
#endif // SILU_H
