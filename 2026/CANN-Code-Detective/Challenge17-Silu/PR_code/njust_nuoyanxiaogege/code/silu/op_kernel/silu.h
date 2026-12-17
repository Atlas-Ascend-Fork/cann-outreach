/*!
 * \file silu.h
 * \brief Silu 算子 kernel 类定义
 *
 * 计算公式：y = x * sigmoid(x)
 * 复合计算（Sigmoid + Mul），输出 Tensor 复用为中间结果，无需额外临时 Tensor
 */

#ifndef SILU_H
#define SILU_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/activation/sigmoid.h"
#include "silu_tiling_data.h"
#include "silu_tiling_key.h"

namespace NsSilu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename DT_X>
class Silu {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
    {
        if (tilingData->blockFactor <= 0 || tilingData->ubFactor <= 0 || tilingData->totalNum <= 0) {
            return;
        }
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;
        if (offset >= tilingData->totalNum) {
            return;
        }
        const int64_t remaining = tilingData->totalNum - offset;
        blockAligned_ = offset % (32 / sizeof(DT_X)) == 0;
        blockLength_ = remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor;
        tileLength_ = static_cast<uint32_t>(tilingData->ubFactor);
        constexpr uint32_t alignment = 32 / sizeof(DT_X);
        const uint32_t tileBytes = (tileLength_ + alignment - 1) / alignment * 32;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(x) + offset, blockLength_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT_X*>(y) + offset, blockLength_);
        pipe_.InitBuffer(input_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(output_, BUFFER_NUM, tileBytes);
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength_; offset += tileLength_) {
            const int64_t remaining = blockLength_ - offset;
            const uint32_t count = remaining < tileLength_ ? static_cast<uint32_t>(remaining) : tileLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto x = input_.AllocTensor<DT_X>();
        if (offset % (32 / sizeof(DT_X)) == 0 && blockAligned_ && count % (32 / sizeof(DT_X)) == 0) {
            DataCopy(x, xGm_[offset], count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPadExtParams<DT_X> pad{};
            DataCopyPad(x, xGm_[offset], copy, pad);
        }
        input_.EnQue(x);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x = input_.DeQue<DT_X>();
        auto y = output_.AllocTensor<DT_X>();
        Sigmoid(y, x, count);
        Mul(y, x, y, count);
        output_.EnQue(y);
        input_.FreeTensor(x);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = output_.DeQue<DT_X>();
        if (offset % (32 / sizeof(DT_X)) == 0 && blockAligned_ && count % (32 / sizeof(DT_X)) == 0) {
            DataCopy(yGm_[offset], y, count);
        } else {
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(DT_X)), 0, 0, 0};
            DataCopyPad(yGm_[offset], y, copy);
        }
        output_.FreeTensor(y);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> input_;
    TQue<TPosition::VECOUT, BUFFER_NUM> output_;
    GlobalTensor<DT_X> xGm_;
    GlobalTensor<DT_X> yGm_;
    bool blockAligned_ = false;
    int64_t blockLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsSilu
#endif // SILU_H
