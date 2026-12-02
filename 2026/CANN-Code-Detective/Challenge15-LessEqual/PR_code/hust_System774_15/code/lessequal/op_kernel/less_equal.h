#ifndef LESSEQUAL_H
#define LESSEQUAL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"
namespace NsLessEqual {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
template <typename T>
class LessEqual {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LessEqualTilingData* data)
    {
        data_ = data;
        blockOffset_ = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        if (blockOffset_ >= data->totalNum) return;
        const int64_t remaining = data->totalNum - blockOffset_;
        blockLength_ = remaining < data->blockFactor ? remaining : data->blockFactor;
        ubLength_ = data->ubFactor;
        x1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1));
        x2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2));
        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + blockOffset_, blockLength_);
        pipe_.InitBuffer(x1Queue_, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe_.InitBuffer(x2Queue_, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, ubLength_);
        pipe_.InitBuffer(maskBuffer_, (ubLength_ / 8 + 31) / 32 * 32);
        pipe_.InitBuffer(onesBuffer_, ubLength_ * sizeof(half));
        pipe_.InitBuffer(valuesBuffer_, ubLength_ * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
            const int64_t remaining = blockLength_ - offset;
            const int64_t count = remaining < ubLength_ ? remaining : ubLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }
private:
    __aicore__ inline void Load(LocalTensor<T>& local, GlobalTensor<T>& global,
                               int64_t offset, int64_t count)
    {
        if (count % 128 == 0) {
            DataCopy(local, global[offset], static_cast<uint32_t>(count));
        } else {
            // Compare needs a 256-byte multiple. Pad locally without overreading GM.
            const int64_t padded = (count + 127) / 128 * 128;
            Duplicate(local, static_cast<T>(0), static_cast<uint32_t>(padded));
            const auto event = pipe_.FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(event);
            WaitFlag<HardEvent::V_MTE2>(event);
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{true, 0, 0, 0};
            DataCopyPad(local, global[offset], params, padding);
        }
    }
    __aicore__ inline void CopyIn(int64_t offset, int64_t count)
    {
        auto a = x1Queue_.template AllocTensor<T>();
        auto b = x2Queue_.template AllocTensor<T>();
        if (data_->broadcastRank == 0) {
            Load(a, x1GM_, blockOffset_ + offset, count);
            Load(b, x2GM_, blockOffset_ + offset, count);
        } else {
            // General broadcast gather; equal shapes use the faster DMA path above.
            const auto before = pipe_.FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(before);
            WaitFlag<HardEvent::V_S>(before);
            const int64_t padded = (count + 127) / 128 * 128;
            for (int64_t j = 0; j < padded; ++j) {
                int64_t aOffset = 0, bOffset = 0;
                if (j < count) {
                    int64_t index = blockOffset_ + offset + j;
                    for (int64_t d = data_->broadcastRank - 1; d >= 0; --d) {
                        const int64_t coordinate = index % data_->outputDims[d];
                        index /= data_->outputDims[d];
                        aOffset += coordinate * data_->x1Strides[d];
                        bOffset += coordinate * data_->x2Strides[d];
                    }
                    a.SetValue(j, x1GM_.GetValue(aOffset));
                    b.SetValue(j, x2GM_.GetValue(bOffset));
                } else {
                    a.SetValue(j, static_cast<T>(0));
                    b.SetValue(j, static_cast<T>(0));
                }
            }
            const auto after = pipe_.FetchEventID(HardEvent::S_V);
            SetFlag<HardEvent::S_V>(after);
            WaitFlag<HardEvent::S_V>(after);
        }
        x1Queue_.EnQue(a);
        x2Queue_.EnQue(b);
    }
    __aicore__ inline void Compute(int64_t count)
    {
        auto a = x1Queue_.template DeQue<T>();
        auto b = x2Queue_.template DeQue<T>();
        auto y = yQueue_.template AllocTensor<uint8_t>();
        auto mask = maskBuffer_.template Get<uint8_t>();
        auto ones = onesBuffer_.template Get<half>();
        auto values = valuesBuffer_.template Get<half>();
        const uint32_t padded = static_cast<uint32_t>((count + 127) / 128 * 128);
        // Compare packs predicates into bits; bool tensors need one byte per element.
        AscendC::Compare(mask, a, b, CMPMODE::LE, padded);
        Duplicate(ones, static_cast<half>(1), padded);
        PipeBarrier<PIPE_V>();
        Select(values, mask, ones, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, padded);
        PipeBarrier<PIPE_V>();
        Cast(y, values, RoundMode::CAST_NONE, padded);
        yQueue_.EnQue(y);
        x1Queue_.FreeTensor(a);
        x2Queue_.FreeTensor(b);
    }
    __aicore__ inline void CopyOut(int64_t offset, int64_t count)
    {
        auto y = yQueue_.template DeQue<uint8_t>();
        if (count % 32 == 0) {
            DataCopy(yGM_[offset], y, static_cast<uint32_t>(count));
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count), 0, 0, 0};
            DataCopyPad(yGM_[offset], y, params);
        }
        yQueue_.FreeTensor(y);
    }
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_, x2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue_;
    TBuf<TPosition::VECCALC> maskBuffer_, onesBuffer_, valuesBuffer_;
    GlobalTensor<T> x1GM_, x2GM_;
    GlobalTensor<uint8_t> yGM_;
    const LessEqualTilingData* data_ = nullptr;
    int64_t blockOffset_ = 0, blockLength_ = 0, ubLength_ = 0;
};
}
#endif
