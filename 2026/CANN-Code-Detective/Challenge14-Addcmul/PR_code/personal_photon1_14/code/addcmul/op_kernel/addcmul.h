#ifndef PHOTONGG_ADDCMUL_H
#define PHOTONGG_ADDCMUL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;

template <typename DT_X>
class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                               const AddcmulTilingData* tilingData)
    {
        value_ = tilingData->value;
        tileNum_ = tilingData->tileNum;
        constexpr uint32_t ALIGN = 16;
        const uint32_t rawLength = (static_cast<uint64_t>(tilingData->totalLength) + GetBlockNum() - 1) / GetBlockNum();
        const uint32_t alignedLength = (rawLength + ALIGN - 1) / ALIGN * ALIGN;
        const uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * alignedLength;
        blockLength_ = offset < tilingData->totalLength
            ? Min(alignedLength, static_cast<uint32_t>(tilingData->totalLength - offset)) : 0;
        const uint32_t blockLength = blockLength_;
        const uint32_t chunks = tileNum_ * BUFFER_NUM;
        tileLength_ = ((alignedLength + chunks * ALIGN - 1) / (chunks * ALIGN)) * ALIGN;
        tileLength_ = tileLength_ == 0 ? ALIGN : Min(tileLength_, 1024);
        inputGm_.SetGlobalBuffer((__gm__ DT_X*)input + offset, blockLength);
        x1Gm_.SetGlobalBuffer((__gm__ DT_X*)x1 + offset, blockLength);
        x2Gm_.SetGlobalBuffer((__gm__ DT_X*)x2 + offset, blockLength);
        yGm_.SetGlobalBuffer((__gm__ DT_X*)y + offset, blockLength);
        pipe_.InitBuffer(inputQ_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(x1Q_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(x2Q_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        pipe_.InitBuffer(yQ_, BUFFER_NUM, tileLength_ * sizeof(DT_X));
        // FP32 scratch preserves the float attribute and avoids intermediate FP16 rounding.
        pipe_.InitBuffer(calcBuf_, 3 * tileLength_ * sizeof(float));
        pipe_.InitBuffer(valueBuf_, tileLength_ * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        for (uint32_t offset = 0; offset < blockLength_; offset += tileLength_) {
            const uint32_t currentNum = Min(tileLength_, blockLength_ - offset);
            CopyIn(offset, currentNum);
            Compute(currentNum);
            CopyOut(offset, currentNum);
        }
    }
private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t currentNum)
    {
        auto input = inputQ_.AllocTensor<DT_X>();
        auto x1 = x1Q_.AllocTensor<DT_X>();
        auto x2 = x2Q_.AllocTensor<DT_X>();
        DataCopyExtParams params{1, currentNum * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0};
        DataCopyPadExtParams<DT_X> padding{false, 0, 0, 0};
        DataCopyPad(input, inputGm_[offset], params, padding);
        DataCopyPad(x1, x1Gm_[offset], params, padding);
        DataCopyPad(x2, x2Gm_[offset], params, padding);
        inputQ_.EnQue(input);
        x1Q_.EnQue(x1);
        x2Q_.EnQue(x2);
    }
    __aicore__ inline void Compute(uint32_t currentNum)
    {
        auto input = inputQ_.DeQue<DT_X>();
        auto x1 = x1Q_.DeQue<DT_X>();
        auto x2 = x2Q_.DeQue<DT_X>();
        auto y = yQ_.AllocTensor<DT_X>();
        auto scratch = calcBuf_.Get<float>();
        auto value = valueBuf_.Get<float>();
        Duplicate(value, value_, currentNum);
        if constexpr (sizeof(DT_X) == sizeof(float)) {
            Mul(scratch, x1, x2, currentNum);
            Mul(scratch, scratch, value, currentNum);
            Add(y, input, scratch, currentNum);
        } else {
            auto inputFloat = scratch;
            auto product = scratch[tileLength_];
            auto outputFloat = scratch[2 * tileLength_];
            Cast(inputFloat, input, RoundMode::CAST_NONE, currentNum);
            Cast(product, x1, RoundMode::CAST_NONE, currentNum);
            Cast(outputFloat, x2, RoundMode::CAST_NONE, currentNum);
            Mul(product, product, outputFloat, currentNum);
            Mul(product, product, value, currentNum);
            Add(outputFloat, inputFloat, product, currentNum);
            Cast(y, outputFloat, RoundMode::CAST_RINT, currentNum);
        }
        yQ_.EnQue(y);
        inputQ_.FreeTensor(input);
        x1Q_.FreeTensor(x1);
        x2Q_.FreeTensor(x2);
    }
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t currentNum)
    {
        auto y = yQ_.DeQue<DT_X>();
        DataCopyExtParams params{1, currentNum * static_cast<uint32_t>(sizeof(DT_X)), 0, 0, 0};
        DataCopyPad(yGm_[offset], y, params);
        yQ_.FreeTensor(y);
    }
    GlobalTensor<DT_X> inputGm_, x1Gm_, x2Gm_, yGm_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQ_, x1Q_, x2Q_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQ_;
    TBuf<QuePosition::VECCALC> calcBuf_, valueBuf_;
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    uint32_t blockLength_;
    uint32_t tileNum_;
    uint32_t tileLength_;
    float value_;
};
}
#endif
