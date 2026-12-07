/*!
 * \file logaddexp.h
 * \brief Logaddexp 算子 kernel 类定义
 */

#ifndef LOGADDEXP_H
#define LOGADDEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logaddexp_tiling_data.h"
#include "logaddexp_tiling_key.h"

namespace NsLogaddexp {

using namespace AscendC;

class Logaddexp {
public:
    __aicore__ inline Logaddexp() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData& tiling)
    {
        const int64_t blockIdx = GetBlockIdx();
        if (tiling.totalNum <= 0 || tiling.blockFactor <= 0 || tiling.ubFactor <= 0 ||
            blockIdx > (tiling.totalNum - 1) / tiling.blockFactor) {
            return;
        }

        const int64_t start = blockIdx * tiling.blockFactor;
        const int64_t remaining = tiling.totalNum - start;
        blockLength_ = remaining < tiling.blockFactor ? remaining : tiling.blockFactor;
        tileLength_ = static_cast<uint32_t>(tiling.ubFactor);

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x) + start, blockLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + start, blockLength_);
        zGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z) + start, blockLength_);

        const uint32_t tileBytes = tileLength_ * kElementBytes;
        pipe_.InitBuffer(xQueue_, LogaddexpConfig::kQueueBuffers, tileBytes);
        pipe_.InitBuffer(yQueue_, LogaddexpConfig::kQueueBuffers, tileBytes);
        pipe_.InitBuffer(zQueue_, LogaddexpConfig::kQueueBuffers, tileBytes);
        pipe_.InitBuffer(scratch_, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength_; offset += tileLength_) {
            const int64_t remaining = blockLength_ - offset;
            const uint32_t valid = remaining < tileLength_ ? static_cast<uint32_t>(remaining) : tileLength_;
            const uint32_t computeCount = ((valid + kBlockElements - 1) / kBlockElements) * kBlockElements;
            CopyIn(offset, valid, computeCount);
            Compute(computeCount);
            CopyOut(offset, valid, computeCount);
        }
    }

private:
    static constexpr uint32_t kElementBytes = sizeof(float);
    static constexpr uint32_t kBlockElements = LogaddexpConfig::kBlockBytes / kElementBytes;

    __aicore__ inline void CopyIn(int64_t offset, uint32_t valid, uint32_t computeCount)
    {
        auto xLocal = xQueue_.AllocTensor<float>();
        auto yLocal = yQueue_.AllocTensor<float>();
        if (valid == computeCount) {
            DataCopy(xLocal, xGm_[offset], valid);
            DataCopy(yLocal, yGm_[offset], valid);
        } else {
            const DataCopyExtParams copy{1, valid * kElementBytes, 0, 0, 0};
            const DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(computeCount - valid), 0.0f};
            DataCopyPad(xLocal, xGm_[offset], copy, pad);
            DataCopyPad(yLocal, yGm_[offset], copy, pad);
        }
        xQueue_.EnQue(xLocal);
        yQueue_.EnQue(yLocal);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto xLocal = xQueue_.DeQue<float>();
        auto yLocal = yQueue_.DeQue<float>();
        auto zLocal = zQueue_.AllocTensor<float>();
        auto correction = scratch_.Get<float>();

        // m = max(x, y), d = min(x, y) - m <= 0.
        // 对有限输入，z = m + ln(1 + exp(d))。
        Max(zLocal, xLocal, yLocal, count);
        Min(correction, xLocal, yLocal, count);
        PipeBarrier<PIPE_V>();
        Sub(correction, correction, zLocal, count);
        PipeBarrier<PIPE_V>();
        Exp(correction, correction, count);
        PipeBarrier<PIPE_V>();
        Adds(correction, correction, 1.0f, count);
        PipeBarrier<PIPE_V>();
        Ln(correction, correction, count);
        PipeBarrier<PIPE_V>();
        Add(zLocal, zLocal, correction, count);

        zQueue_.EnQue(zLocal);
        xQueue_.FreeTensor(xLocal);
        yQueue_.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t valid, uint32_t computeCount)
    {
        auto zLocal = zQueue_.DeQue<float>();
        if (valid == computeCount) {
            DataCopy(zGm_[offset], zLocal, valid);
        } else {
            // 非对齐写回的 blockLen 按字节计，只写真实元素。
            const DataCopyExtParams copy{1, valid * kElementBytes, 0, 0, 0};
            DataCopyPad(zGm_[offset], zLocal, copy);
        }
        zQueue_.FreeTensor(zLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> zQueue_;
    TBuf<QuePosition::VECCALC> scratch_;
    GlobalTensor<float> xGm_;
    GlobalTensor<float> yGm_;
    GlobalTensor<float> zGm_;
    int64_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsLogaddexp
#endif // LOGADDEXP_H
