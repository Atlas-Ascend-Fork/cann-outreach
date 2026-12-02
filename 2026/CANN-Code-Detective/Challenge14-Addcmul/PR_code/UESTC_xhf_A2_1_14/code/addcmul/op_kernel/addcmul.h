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
        blockLength_ = data->blockFactor;
        ubLength_ = data->ubFactor;
        value_ = data->value;
        const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
        inputGM.SetGlobalBuffer((__gm__ T*)input + offset, blockLength_);
        x1GM.SetGlobalBuffer((__gm__ T*)x1 + offset, blockLength_);
        x2GM.SetGlobalBuffer((__gm__ T*)x2 + offset, blockLength_);
        yGM.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
        pipe.InitBuffer(inputQueue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(x1Queue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(x2Queue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(yQueue, BUFFER_NUM, ubLength_ * sizeof(T));
        pipe.InitBuffer(productBuffer, ubLength_ * sizeof(float));
        pipe.InitBuffer(auxBuffer, ubLength_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {
            const int64_t remaining = blockLength_ - offset;
            const uint32_t count = static_cast<uint32_t>(remaining < ubLength_ ? remaining : ubLength_);
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto input = inputQueue.AllocTensor<T>();
        auto x1 = x1Queue.AllocTensor<T>();
        auto x2 = x2Queue.AllocTensor<T>();
        DataCopy(input, inputGM[offset], count);
        DataCopy(x1, x1GM[offset], count);
        DataCopy(x2, x2GM[offset], count);
        inputQueue.EnQue(input);
        x1Queue.EnQue(x1);
        x2Queue.EnQue(x2);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto input = inputQueue.DeQue<T>();
        auto x1 = x1Queue.DeQue<T>();
        auto x2 = x2Queue.DeQue<T>();
        auto y = yQueue.AllocTensor<T>();
        auto product = productBuffer.Get<float>();
        auto aux = auxBuffer.Get<float>();
        if constexpr (std::is_same<T, half>::value) {
            // Float32 intermediates avoid half overflow and extra rounding.
            Cast(product, x1, RoundMode::CAST_NONE, count);
            Cast(aux, x2, RoundMode::CAST_NONE, count);
            Mul(product, product, aux, count);
            Duplicate(aux, value_, count);
            Mul(product, product, aux, count);
            Cast(aux, input, RoundMode::CAST_NONE, count);
            Add(product, product, aux, count);
            Cast(y, product, RoundMode::CAST_RINT, count);
        } else {
            Mul(product, x1, x2, count);
            Duplicate(aux, value_, count);
            Mul(product, product, aux, count);
            Add(y, input, product, count);
        }
        yQueue.EnQue(y);
        inputQueue.FreeTensor(input);
        x1Queue.FreeTensor(x1);
        x2Queue.FreeTensor(x2);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto y = yQueue.DeQue<T>();
        DataCopy(yGM[offset], y, count);
        yQueue.FreeTensor(y);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue, x1Queue, x2Queue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    TBuf<QuePosition::VECCALC> productBuffer, auxBuffer;
    GlobalTensor<T> inputGM, x1GM, x2GM, yGM;
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float value_ = 1.0f;
};
} // namespace NsAddcmul
#endif
