     #ifndef GELU_H
    #define GELU_H
    #include "kernel_operator.h"
    #include "gelu_tiling_data.h"
#include "gelu_tiling_key.h"
    using namespace AscendC;
    namespace NsGelu {
    constexpr int32_t BUFFER_NUM = 2;
    template <typename T>
  class Gelu {
    public:
    __aicore__ inline Gelu() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData);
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
    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    };
    template <typename T>
    __aicore__ inline void Gelu<T>::Init(GM_ADDR x, GM_ADDR y, const GeluTilingData* tilingData)
    {
    blockLength_ = tilingData->blockFactor;
    ubLength_ = tilingData->ubFactor;
    inputGMX.SetGlobalBuffer((__gm__ T*)x + blockLength_ * GetBlockIdx(), blockLength_);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * GetBlockIdx(), blockLength_);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
    }
    template <typename T>
    __aicore__ inline void Gelu<T>::CopyIn(int64_t progress, int64_t currentNum)
    {
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    DataCopy(xLocal, inputGMX[progress * ubLength_], currentNum);
    inputQueueX.EnQue(xLocal);
    }
    template <typename T>
    __aicore__ inline void Gelu<T>::Compute(int64_t currentNum)
    {
    LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
    AscendC::Gelu(yLocal, xLocal, currentNum);
    outputQueueY.EnQue(yLocal);
    inputQueueX.FreeTensor(xLocal);
    }
    template <typename T>
    __aicore__ inline void Gelu<T>::CopyOut(int64_t progress, int64_t currentNum)
    {
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    DataCopy(outputGMY[progress * ubLength_], yLocal, currentNum);
    outputQueueY.FreeTensor(yLocal);
    }
    template <typename T>
    __aicore__ inline void Gelu<T>::Process()
    {
    int64_t loopCount = blockLength_ / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
    CopyIn(i, ubLength_);
    Compute(ubLength_);
    CopyOut(i, ubLength_);
    }
    }
    } // namespace NsGelu
    #endif    
