/*!

 * \file leakyrelu.h

 * \brief Leakyrelu 算子 kernel 类定义

 */



#ifndef LEAKYRELU_H

#define LEAKYRELU_H



#include "kernel_operator.h"

#include "kernel_tiling/kernel_tiling.h"

#include "leakyrelu_tiling_data.h"

#include "leakyrelu_tiling_key.h"



namespace NsLeakyrelu {



using namespace AscendC;



constexpr int32_t BUFFER_NUM = 2;



template <typename T>

class Leakyrelu {

public:

    __aicore__ inline Leakyrelu(){};



    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData);

    __aicore__ inline void Process();



private:

    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);

    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    __aicore__ inline void Compute(int64_t currentNum);



private:

    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;

    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;



    GlobalTensor<T> inputGMX;

    GlobalTensor<T> outputGMY;



    TBuf<QuePosition::VECCALC> computeBuffer;

    TBuf<QuePosition::VECCALC> scaledBuffer;

    TBuf<QuePosition::VECCALC> maskBuffer;

    float negativeSlope_ = 0.01F;

    int64_t blockLength_ = 0;

    int64_t ubLength_ = 0;

};



// Each core owns an aligned, non-overlapping slice of the flat tensor.

template <typename T>

__aicore__ inline void Leakyrelu<T>::Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tilingData)

{

    const int64_t offset = static_cast<int64_t>(GetBlockIdx()) * tilingData->blockFactor;

    const int64_t remaining = tilingData->totalNum - offset;

    blockLength_ = remaining > 0 ? (remaining < tilingData->blockFactor ? remaining : tilingData->blockFactor) : 0;

    ubLength_ = tilingData->ubFactor;

    negativeSlope_ = tilingData->negativeSlope;

    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);

    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));

    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));

    pipe.InitBuffer(computeBuffer, ubLength_ * sizeof(float));

    pipe.InitBuffer(scaledBuffer, ubLength_ * sizeof(float));

    pipe.InitBuffer(maskBuffer, ((ubLength_ + 255) / 256) * 32);

}



template <typename T>

__aicore__ inline void Leakyrelu<T>::CopyIn(int64_t progress, int64_t currentNum)

{

    LocalTensor<T> input = inputQueueX.AllocTensor<T>();

    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};

    DataCopyPadExtParams<T> padding{false, 0, 0, 0};

    DataCopyPad(input, inputGMX[progress], copy, padding);

    inputQueueX.EnQue(input);

}



template <typename T>

__aicore__ inline void Leakyrelu<T>::Compute(int64_t currentNum)

{

    LocalTensor<T> input = inputQueueX.DeQue<T>();

    LocalTensor<T> output = outputQueueY.AllocTensor<T>();

    LocalTensor<float> work = computeBuffer.Get<float>();

    LocalTensor<float> scaled = scaledBuffer.Get<float>();

    LocalTensor<uint8_t> positive = maskBuffer.Get<uint8_t>();

    const uint32_t aligned = static_cast<uint32_t>(((currentNum + 63) / 64) * 64);

    Duplicate(work, 0.0F, aligned);

    if constexpr (sizeof(T) == sizeof(half)) {

        Cast(work, input, RoundMode::CAST_NONE, currentNum);

    } else {

        Muls(work, input, 1.0F, currentNum);

    }

    CompareScalar(positive, work, 0.0F, CMPMODE::GT, aligned);

    Muls(scaled, work, negativeSlope_, aligned);

    // Selection by the sign of x also supports negative slopes and slopes > 1.

    Select(scaled, positive, work, scaled, SELMODE::VSEL_TENSOR_TENSOR_MODE, aligned);

    if constexpr (sizeof(T) == sizeof(half)) {

        Cast(output, scaled, RoundMode::CAST_RINT, currentNum);

    } else {

        Muls(output, scaled, 1.0F, currentNum);

    }

    outputQueueY.EnQue(output);

    inputQueueX.FreeTensor(input);

}



template <typename T>

__aicore__ inline void Leakyrelu<T>::CopyOut(int64_t progress, int64_t currentNum)

{

    LocalTensor<T> output = outputQueueY.DeQue<T>();

    DataCopyExtParams copy{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};

    DataCopyPad(outputGMY[progress], output, copy);

    outputQueueY.FreeTensor(output);

}



template <typename T>

__aicore__ inline void Leakyrelu<T>::Process()

{

    for (int64_t offset = 0; offset < blockLength_; offset += ubLength_) {

        const int64_t remaining = blockLength_ - offset;

        const int64_t currentNum = remaining < ubLength_ ? remaining : ubLength_;

        CopyIn(offset, currentNum);

        Compute(currentNum);

        CopyOut(offset, currentNum);

    }

}



template <typename T, bool FixedSlope>
__aicore__ inline void RunFixed(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    using namespace AscendC;
    constexpr uint32_t count = 4096;
    constexpr uint32_t bytes = count * sizeof(T);
    InitSocState();
    const uint32_t start = GetBlockIdx() * count;
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, count);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, count);
    LocalTensor<T> inUb(TPosition::VECIN, 0, count);
    LocalTensor<T> outUb(TPosition::VECOUT, bytes, count);

    DataCopy(inUb, input, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    float slope = 0.01F;
    if constexpr (!FixedSlope) {
        // Load just the scalar attribute while DMA brings in the input tile.
        slope = reinterpret_cast<__gm__ const LeakyreluTilingData*>(tiling)->negativeSlope;
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if constexpr (sizeof(T) == sizeof(half)) {
        LocalTensor<float> work(TPosition::VECCALC, 2 * bytes, count);
        Cast(work, inUb, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        LeakyRelu(work, work, slope, 64UL, 64, {1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Cast(outUb, work, RoundMode::CAST_RINT, count);
    } else {
        LeakyRelu(outUb, inUb, slope, 64UL, 64, {1, 1, 8, 8});
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, outUb, count);
}

} // namespace NsLeakyrelu

#endif // LEAKYRELU_H

