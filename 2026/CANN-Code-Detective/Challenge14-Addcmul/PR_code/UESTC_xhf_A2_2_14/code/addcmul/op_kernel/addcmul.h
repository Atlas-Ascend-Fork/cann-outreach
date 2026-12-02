#ifndef ADDCMUL_H
#define ADDCMUL_H
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "addcmul_tiling_data.h"
#include "addcmul_tiling_key.h"

namespace NsAddcmul {
using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Addcmul {
public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                                const AddcmulTilingData* data)
    {
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * data->blockFactor;
        const int64_t remaining = data->totalNum - offset;
        blockLength_ = remaining > 0 ? (remaining < data->blockFactor ? remaining : data->blockFactor) : 0;
        ubLength_ = data->ubFactor;
        value_ = data->value;
        if (blockLength_ == 0) {
            return;
        }
        inputGM.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
        x1GM.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
        x2GM.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
        outputGM.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
        pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(x1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(scratchA, ubLength_ * sizeof(float));
        pipe.InitBuffer(scratchB, ubLength_ * sizeof(float));
        pipe.InitBuffer(scratchC, ubLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
            const int64_t count = blockLength_ - offset < ubLength_ ? blockLength_ - offset : ubLength_;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void Load(LocalTensor<T>& local, GlobalTensor<T>& global,
                                int64_t offset, int64_t count)
    {
        if (count * sizeof(T) % 32 == 0) {
            DataCopy(local, global[offset], count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padding{false, 0, 0, 0};
            DataCopyPad(local, global[offset], params, padding);
        }
    }
    __aicore__ inline void CopyIn(int64_t offset, int64_t count)
    {
        auto input = inputQueue.AllocTensor<T>();
        auto x1 = x1Queue.AllocTensor<T>();
        auto x2 = x2Queue.AllocTensor<T>();
        Load(input, inputGM, offset, count);
        Load(x1, x1GM, offset, count);
        Load(x2, x2GM, offset, count);
        inputQueue.EnQue(input);
        x1Queue.EnQue(x1);
        x2Queue.EnQue(x2);
    }
    __aicore__ inline void Compute(int64_t count)
    {
        auto input = inputQueue.DeQue<T>();
        auto x1 = x1Queue.DeQue<T>();
        auto x2 = x2Queue.DeQue<T>();
        auto output = outputQueue.AllocTensor<T>();
        auto a = scratchA.Get<float>();
        auto b = scratchB.Get<float>();
        auto c = scratchC.Get<float>();
        if constexpr (std::is_same<T, half>::value) {
            // Promote half inputs to avoid rounding/overflow before the final result.
            Cast(a, input, RoundMode::CAST_NONE, count);
            Cast(b, x1, RoundMode::CAST_NONE, count);
            Cast(c, x2, RoundMode::CAST_NONE, count);
            Mul(b, b, c, count);
            Duplicate(c, value_, count);
            Mul(b, b, c, count);
            Add(b, a, b, count);
            Cast(output, b, RoundMode::CAST_RINT, count);
        } else {
            Duplicate(a, value_, count);
            Mul(output, x1, x2, count);
            Mul(output, output, a, count);
            Add(output, input, output, count);
        }
        outputQueue.EnQue(output);
        inputQueue.FreeTensor(input);
        x1Queue.FreeTensor(x1);
        x2Queue.FreeTensor(x2);
    }
    __aicore__ inline void CopyOut(int64_t offset, int64_t count)
    {
        auto output = outputQueue.DeQue<T>();
        if (count * sizeof(T) % 32 == 0) {
            DataCopy(outputGM[offset], output, count);
        } else {
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(outputGM[offset], output, params);
        }
        outputQueue.FreeTensor(output);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue, x1Queue, x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> scratchA, scratchB, scratchC;
    GlobalTensor<T> inputGM, x1GM, x2GM, outputGM;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};
} // namespace NsAddcmul
#endif
