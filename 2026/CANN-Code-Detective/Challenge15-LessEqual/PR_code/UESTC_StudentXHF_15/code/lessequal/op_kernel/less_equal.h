#ifndef LESSEQUAL_H
#define LESSEQUAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"

namespace NsLessEqual {
using namespace AscendC;

template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* tiling)
    {
        blockLength_ = tiling->blockFactor;
        tileLength_ = static_cast<uint32_t>(tiling->ubFactor);
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
        lhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + offset, blockLength_);
        rhsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + offset, blockLength_);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + offset, blockLength_);
        pipe_.InitBuffer(lhsQueue_, 2, tileLength_ * sizeof(T));
        pipe_.InitBuffer(rhsQueue_, 2, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outputQueue_, 2, tileLength_ * sizeof(uint8_t));
        pipe_.InitBuffer(maskBuffer_, tileLength_ / 8);
        pipe_.InitBuffer(onesBuffer_, tileLength_ * sizeof(half));
        pipe_.InitBuffer(zerosBuffer_, tileLength_ * sizeof(half));
        pipe_.InitBuffer(selectedBuffer_, tileLength_ * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        auto ones = onesBuffer_.Get<half>();
        auto zeros = zerosBuffer_.Get<half>();
        Duplicate(ones, static_cast<half>(1), tileLength_);
        Duplicate(zeros, static_cast<half>(0), tileLength_);
        // The host assigns a whole number of 256-element tiles to each core.
        for (int64_t offset = 0; offset < blockLength_; offset += tileLength_) {
            CopyIn(offset);
            Compute();
            CopyOut(offset);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset)
    {
        auto lhs = lhsQueue_.template AllocTensor<T>();
        auto rhs = rhsQueue_.template AllocTensor<T>();
        DataCopy(lhs, lhsGm_[offset], tileLength_);
        DataCopy(rhs, rhsGm_[offset], tileLength_);
        lhsQueue_.EnQue(lhs);
        rhsQueue_.EnQue(rhs);
    }

    __aicore__ inline void Compute()
    {
        auto lhs = lhsQueue_.template DeQue<T>();
        auto rhs = rhsQueue_.template DeQue<T>();
        auto mask = maskBuffer_.Get<uint8_t>();
        auto selected = selectedBuffer_.Get<half>();
        auto result = outputQueue_.AllocTensor<uint8_t>();

        // Compare keeps the input precision. Select materializes each mask bit as an exact 0 or 1.
        Compare(mask, lhs, rhs, CMPMODE::LE, tileLength_);
        PipeBarrier<PIPE_V>();
        Select(selected, mask, onesBuffer_.Get<half>(), zerosBuffer_.Get<half>(),
               SELMODE::VSEL_TENSOR_TENSOR_MODE, tileLength_);
        PipeBarrier<PIPE_V>();
        Cast(result, selected, RoundMode::CAST_NONE, tileLength_);
        outputQueue_.EnQue(result);
        lhsQueue_.FreeTensor(lhs);
        rhsQueue_.FreeTensor(rhs);
    }

    __aicore__ inline void CopyOut(int64_t offset)
    {
        auto result = outputQueue_.DeQue<uint8_t>();
        DataCopy(outputGm_[offset], result, tileLength_);
        outputQueue_.FreeTensor(result);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> lhsQueue_, rhsQueue_;
    TQue<QuePosition::VECOUT, 2> outputQueue_;
    TBuf<TPosition::VECCALC> maskBuffer_, onesBuffer_, zerosBuffer_, selectedBuffer_;
    GlobalTensor<T> lhsGm_, rhsGm_;
    GlobalTensor<uint8_t> outputGm_;
    int64_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsLessEqual
#endif
