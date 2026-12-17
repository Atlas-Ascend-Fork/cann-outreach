/*!
 * \file silu.h
  * \brief Silu 算子 kernel 类定义
   */

   #ifndef SILU_H
   #define SILU_H

   #include "kernel_operator.h"
   #include "adv_api/activation/silu.h"
   #include "kernel_tiling/kernel_tiling.h"
   #include "silu_tiling_data.h"
   #include "silu_tiling_key.h"

   namespace NsSilu {

   using namespace AscendC;

   constexpr int32_t BUFFER_NUM = 2;

   template <typename T>
   class Silu {
   public:
       __aicore__ inline Silu(){};

           __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData);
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

                                                   int64_t totalNum_ = 0;
                                                       int64_t blockLength_ = 0;
                                                           int64_t ubLength_ = 0;
                                                           };

                                                           template <typename T>
                                                           __aicore__ inline void Silu<T>::Init(GM_ADDR x, GM_ADDR y, const SiluTilingData* tilingData)
                                                           {
                                                               totalNum_ = tilingData->totalNum;
                                                                   blockLength_ = tilingData->blockFactor;
                                                                       ubLength_ = tilingData->ubFactor;
                                                                           if (totalNum_ <= 0 || blockLength_ <= 0 || ubLength_ <= 0) {
                                                                                   return;
                                                                                       }

                                                                                           int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
                                                                                               int64_t safeOffset = blockOffset < totalNum_ ? blockOffset : totalNum_;
                                                                                                   int64_t validLength = totalNum_ - safeOffset;
                                                                                                       if (validLength > blockLength_) {
                                                                                                               validLength = blockLength_;
                                                                                                                   }

                                                                                                                       inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + safeOffset, validLength);
                                                                                                                           outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + safeOffset, validLength);

                                                                                                                               uint32_t bufferBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
                                                                                                                                   pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufferBytes);
                                                                                                                                       pipe.InitBuffer(outputQueueY, BUFFER_NUM, bufferBytes);
                                                                                                                                       }

                                                                                                                                       template <typename T>
                                                                                                                                       __aicore__ inline void Silu<T>::CopyIn(int64_t progress, int64_t currentNum)
                                                                                                                                       {
    LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    // 使用 DataCopyPad 处理 totalNum 非 32B 对齐时的尾部，避免越界与脏数据
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, inputGMX[progress], copyParams, padParams);
    inputQueueX.EnQue(xLocal);
                                                                                                                                                       }

                                                                                                                                                       template <typename T>
                                                                                                                                                       __aicore__ inline void Silu<T>::Compute(int64_t currentNum)
                                                                                                                                                       {
                                                                                                                                                           LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
                                                                                                                                                               LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    // 官方融合 API：silu(x) = x / (1 + exp(-x))，内部做了流水优化
    // 向量指令要求 calCount 按 32B 对齐（fp32 为 8 元素、fp16 为 16 元素）；
    // 尾部多算的 padding 值不会写回 GM
    int64_t alignedBytes = ((currentNum * static_cast<int64_t>(sizeof(T)) + 31) / 32) * 32;
    int64_t alignedNum = alignedBytes / static_cast<int64_t>(sizeof(T));
    AscendC::Silu<T, false>(yLocal, xLocal, static_cast<uint32_t>(alignedNum));

                                                                                                                                                                           outputQueueY.EnQue(yLocal);
                                                                                                                                                                               inputQueueX.FreeTensor(xLocal);
                                                                                                                                                                               }

                                                                                                                                                                               template <typename T>
                                                                                                                                                                               __aicore__ inline void Silu<T>::CopyOut(int64_t progress, int64_t currentNum)
                                                                                                                                                                               {
    LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    // 只写回有效长度，避免尾部块越界写或覆盖相邻块
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY[progress], yLocal, copyParams);
    outputQueueY.FreeTensor(yLocal);
                                                                                                                                                                                           }

                                                                                                                                                                                           template <typename T>
                                                                                                                                                                                           __aicore__ inline void Silu<T>::Process()
                                                                                                                                                                                           {
                                                                                                                                                                                               if (totalNum_ <= 0 || blockLength_ <= 0 || ubLength_ <= 0) {
                                                                                                                                                                                                       return;
                                                                                                                                                                                                           }

                                                                                                                                                                                                               int64_t blockOffset = static_cast<int64_t>(GetBlockIdx()) * blockLength_;
                                                                                                                                                                                                                   int64_t blockNum = totalNum_ - blockOffset;
                                                                                                                                                                                                                       if (blockNum <= 0) {
                                                                                                                                                                                                                               return;
                                                                                                                                                                                                                                   }
                                                                                                                                                                                                                                       if (blockNum > blockLength_) {
                                                                                                                                                                                                                                               blockNum = blockLength_;
                                                                                                                                                                                                                                                   }

                                                                                                                                                                                                                                                       for (int64_t progress = 0; progress < blockNum; progress += ubLength_) {
                                                                                                                                                                                                                                                               int64_t currentNum = blockNum - progress;
                                                                                                                                                                                                                                                                       if (currentNum > ubLength_) {
                                                                                                                                                                                                                                                                                   currentNum = ubLength_;
                                                                                                                                                                                                                                                                                           }
                                                                                                                                                                                                                                                                                                   CopyIn(progress, currentNum);
                                                                                                                                                                                                                                                                                                           Compute(currentNum);
                                                                                                                                                                                                                                                                                                                   CopyOut(progress, currentNum);
                                                                                                                                                                                                                                                                                                                       }
                                                                                                                                                                                                                                                                                                                       }

                                                                                                                                                                                                                                                                                                                       } // namespace NsSilu
                                                                                                                                                                                                                                                                                                                       #endif // SILU_H