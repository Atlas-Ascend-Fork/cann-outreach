/*!

 * \file less_equal.h

 * \brief LessEqual vector kernel with byte output

 */

#ifndef LESSEQUAL_H

#define LESSEQUAL_H

#include <cstdint>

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

        const int64_t begin = static_cast<int64_t>(AscendC::GetBlockIdx()) * data->blockFactor;

        blockLength_ = begin < data->totalNum ? data->totalNum - begin : 0;

        if (blockLength_ > data->blockFactor) blockLength_ = data->blockFactor;

        if (blockLength_ == 0) return;

        ubLength_ = data->ubFactor;

        x1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + begin, blockLength_);

        x2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + begin, blockLength_);

        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + begin, blockLength_);

        pipe_.InitBuffer(x1Queue_, BUFFER_NUM, ubLength_ * sizeof(T));

        pipe_.InitBuffer(x2Queue_, BUFFER_NUM, ubLength_ * sizeof(T));

        pipe_.InitBuffer(yQueue_, BUFFER_NUM, ubLength_ * sizeof(uint8_t));

        pipe_.InitBuffer(maskBuffer_, ((ubLength_ + 255) / 256) * 32);

        pipe_.InitBuffer(trueBuffer_, ubLength_ * sizeof(T));

        pipe_.InitBuffer(falseBuffer_, ubLength_ * sizeof(T));

        if constexpr (sizeof(T) == sizeof(float)) pipe_.InitBuffer(halfBuffer_, ubLength_ * sizeof(half));

        Duplicate(trueBuffer_.Get<T>(), static_cast<T>(1), static_cast<uint32_t>(ubLength_));

        Duplicate(falseBuffer_.Get<T>(), static_cast<T>(0), static_cast<uint32_t>(ubLength_));

    }



    __aicore__ inline void Process()

    {

        if (blockLength_ == 0) return;

        const int64_t vectorLength = blockLength_ / 256 * 256;

        for (int64_t offset = 0; offset < vectorLength; offset += ubLength_) {

            const uint32_t count = static_cast<uint32_t>(vectorLength - offset < ubLength_ ? vectorLength - offset : ubLength_);

            CopyIn(offset, count);

            Compute(count);

            CopyOut(offset, count);

        }

        // The remaining bytes belong only to this core; no rounded GM write.

        if (vectorLength != blockLength_) {

            PipeBarrier<PIPE_ALL>();

            for (int64_t i = vectorLength; i < blockLength_; ++i) {

                const float a = static_cast<float>(x1GM_.GetValue(i));

                const float b = static_cast<float>(x2GM_.GetValue(i));

                yGM_.SetValue(i, static_cast<uint8_t>(a <= b));

            }

        }

    }



private:

    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)

    {

        auto a = x1Queue_.AllocTensor<T>();

        auto b = x2Queue_.AllocTensor<T>();

        DataCopy(a, x1GM_[offset], count);

        DataCopy(b, x2GM_[offset], count);

        x1Queue_.EnQue(a);

        x2Queue_.EnQue(b);

    }

    __aicore__ inline void Compute(uint32_t count)

    {

        auto a = x1Queue_.DeQue<T>();

        auto b = x2Queue_.DeQue<T>();

        auto output = yQueue_.AllocTensor<uint8_t>();

        auto mask = maskBuffer_.Get<uint8_t>();

        Compare(mask, a, b, CMPMODE::LE, count);

        PipeBarrier<PIPE_V>();

        Select(a, mask, trueBuffer_.Get<T>(), falseBuffer_.Get<T>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, count);

        PipeBarrier<PIPE_V>();

        if constexpr (sizeof(T) == sizeof(half)) {

            Cast(output, a, RoundMode::CAST_NONE, count);

        } else {

            auto values = halfBuffer_.Get<half>();

            Cast(values, a, RoundMode::CAST_RINT, count);

            PipeBarrier<PIPE_V>();

            Cast(output, values, RoundMode::CAST_NONE, count);

        }

        yQueue_.EnQue(output);

        x1Queue_.FreeTensor(a);

        x2Queue_.FreeTensor(b);

    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)

    {

        auto output = yQueue_.DeQue<uint8_t>();

        DataCopy(yGM_[offset], output, count);

        yQueue_.FreeTensor(output);

    }

    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_, x2Queue_;

    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue_;

    TBuf<QuePosition::VECCALC> maskBuffer_, trueBuffer_, falseBuffer_, halfBuffer_;

    GlobalTensor<T> x1GM_, x2GM_;

    GlobalTensor<uint8_t> yGM_;

    int64_t blockLength_ = 0;

    int64_t ubLength_ = 0;

};

template <typename T>
__aicore__ inline void RunFixed(GM_ADDR x1, GM_ADDR x2, GM_ADDR y)
{
    using namespace AscendC;
    constexpr uint32_t count = 4096;
    constexpr uint32_t bytes = count * sizeof(T);
    constexpr uint32_t maskBytes = count / 8;
    InitSocState();
    const uint32_t start = GetBlockIdx() * count;
    GlobalTensor<T> aGm, bGm;
    GlobalTensor<uint8_t> yGm;
    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1) + start, count);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2) + start, count);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + start, count);

    LocalTensor<T> a(TPosition::VECIN, 0, count);
    LocalTensor<T> b(TPosition::VECIN, bytes, count);
    LocalTensor<half> one(TPosition::VECCALC, 2 * bytes, count);
    LocalTensor<uint8_t> mask(TPosition::VECCALC, 3 * bytes, maskBytes);
    LocalTensor<uint8_t> output(TPosition::VECOUT, 3 * bytes + maskBytes, count);
    LocalTensor<half> halfValues(TPosition::VECCALC, 3 * bytes + maskBytes + count, count);

    DataCopy(a, aGm, count);
    DataCopy(b, bGm, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Duplicate(one, static_cast<half>(1), count);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Compare(mask, a, b, CMPMODE::LE, count);
    PipeBarrier<PIPE_V>();
    // Compare writes one packed bit per element for either input dtype.
    Select(halfValues, mask, one, static_cast<half>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    PipeBarrier<PIPE_V>();
    Cast(output, halfValues, RoundMode::CAST_NONE, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(yGm, output, count);
}

} // namespace NsLessEqual

#endif

