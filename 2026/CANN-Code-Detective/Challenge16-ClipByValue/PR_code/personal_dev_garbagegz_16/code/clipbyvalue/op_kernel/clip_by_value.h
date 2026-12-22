/*!
 * \file clip_by_value.h
  * \brief ClipByValue 算子 kernel 类定义
   */
   
   #ifndef CLIPBYVALUE_H
   #define CLIPBYVALUE_H
   
   #include "kernel_operator.h"
   #include "kernel_tiling/kernel_tiling.h"
   #include "clip_by_value_tiling_data.h"
   #include "clip_by_value_tiling_key.h"
   
   namespace NsClipByValue {
   
   using namespace AscendC;
   
   constexpr int32_t BUFFER_NUM = 2;
   
   template <typename T>
   class ClipByValue {
   public:
       __aicore__ inline ClipByValue(){}
           __aicore__ inline void Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData);
               __aicore__ inline void Process();
               private:
                   __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
                       __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
                           __aicore__ inline void Compute(int64_t currentNum);
                           private:
                               TPipe pipe;
                                   TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
                                       TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMin;
                                           TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueMax;
                                               TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
                                                   GlobalTensor<T> inputGMX;
                                                       GlobalTensor<T> inputGMMin;
                                                           GlobalTensor<T> inputGMMax;
                                                               GlobalTensor<T> outputGMY;
                                                                   int64_t blockLength_ = 0;
                                                                       int64_t ubLength_ = 0;
                                                                       };
                                                                       
                                                                       template <typename T>
                                                                       __aicore__ inline void ClipByValue<T>::Init(GM_ADDR x, GM_ADDR clip_value_min, GM_ADDR clip_value_max, GM_ADDR y, const ClipByValueTilingData* tilingData)
                                                                       {
                                                                           blockLength_ = tilingData->blockFactor;
                                                                               ubLength_ = tilingData->ubFactor;
                                                                                   int64_t offset = blockLength_ * GetBlockIdx();
                                                                                       inputGMX.SetGlobalBuffer((__gm__ T*)x + offset, blockLength_);
                                                                                           inputGMMin.SetGlobalBuffer((__gm__ T*)clip_value_min + offset, blockLength_);
                                                                                               inputGMMax.SetGlobalBuffer((__gm__ T*)clip_value_max + offset, blockLength_);
                                                                                                   outputGMY.SetGlobalBuffer((__gm__ T*)y + offset, blockLength_);
                                                                                                       pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
                                                                                                           pipe.InitBuffer(inputQueueMin, BUFFER_NUM, ubLength_ * sizeof(T));
                                                                                                               pipe.InitBuffer(inputQueueMax, BUFFER_NUM, ubLength_ * sizeof(T));
                                                                                                                   pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
                                                                                                                   }
                                                                                                                   
                                                                                                                   template <typename T>
                                                                                                                   __aicore__ inline void ClipByValue<T>::Process()
                                                                                                                   {
                                                                                                                       int64_t loopCount = blockLength_ / ubLength_;
                                                                                                                           for (int64_t progress = 0; progress < loopCount; progress++) {
                                                                                                                                   CopyIn(progress, ubLength_);
                                                                                                                                           Compute(ubLength_);
                                                                                                                                                   CopyOut(progress, ubLength_);
                                                                                                                                                       }
                                                                                                                                                       }
                                                                                                                                                       
                                                                                                                                                       template <typename T>
                                                                                                                                                       __aicore__ inline void ClipByValue<T>::CopyIn(int64_t progress, int64_t currentNum)
                                                                                                                                                       {
                                                                                                                                                           LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
                                                                                                                                                               LocalTensor<T> minLocal = inputQueueMin.AllocTensor<T>();
                                                                                                                                                                   LocalTensor<T> maxLocal = inputQueueMax.AllocTensor<T>();
                                                                                                                                                                       DataCopy(xLocal, inputGMX[progress * ubLength_], static_cast<uint32_t>(currentNum));
                                                                                                                                                                           DataCopy(minLocal, inputGMMin[progress * ubLength_], static_cast<uint32_t>(currentNum));
                                                                                                                                                                               DataCopy(maxLocal, inputGMMax[progress * ubLength_], static_cast<uint32_t>(currentNum));
                                                                                                                                                                                   inputQueueX.EnQue(xLocal);
                                                                                                                                                                                       inputQueueMin.EnQue(minLocal);
                                                                                                                                                                                           inputQueueMax.EnQue(maxLocal);
                                                                                                                                                                                           }
                                                                                                                                                                                           
                                                                                                                                                                                           template <typename T>
                                                                                                                                                                                           __aicore__ inline void ClipByValue<T>::Compute(int64_t currentNum)
                                                                                                                                                                                           {
                                                                                                                                                                                               LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
                                                                                                                                                                                                   LocalTensor<T> minLocal = inputQueueMin.DeQue<T>();
                                                                                                                                                                                                       LocalTensor<T> maxLocal = inputQueueMax.DeQue<T>();
                                                                                                                                                                                                           LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();
                                                                                                                                                                                                               Min(yLocal, xLocal, maxLocal, static_cast<int32_t>(currentNum));
                                                                                                                                                                                                                   Max(yLocal, yLocal, minLocal, static_cast<int32_t>(currentNum));
                                                                                                                                                                                                                    outputQueueY.EnQue(yLocal);
                                                                                                                                                                                                                           inputQueueX.FreeTensor(xLocal);
                                                                                                                                                                                                                               inputQueueMin.FreeTensor(minLocal);
                                                                                                                                                                                                                                   inputQueueMax.FreeTensor(maxLocal);
                                                                                                                                                                                                                                   }
                                                                                                                                                                                                                                   
                                                                                                                                                                                                                                   template <typename T>
                                                                                                                                                                                                                                   __aicore__ inline void ClipByValue<T>::CopyOut(int64_t progress, int64_t currentNum)
                                                                                                                                                                                                                                   {
                                                                                                                                                                                                                                       LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
                                                                                                                                                                                                                                           DataCopy(outputGMY[progress * ubLength_], yLocal, static_cast<uint32_t>(currentNum));
                                                                                                                                                                                                                                               outputQueueY.FreeTensor(yLocal);
                                                                                                                                                                                                                                               }                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       } // namespace NsClipByValue                                                                                                                                                                                                                                        #endif                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    #endif // CLIPBYVALUE_H                                                                                                                                                                                                                                            e__ inline void CopyIn(int64_t progress, int64_t currentNum);                                                                                                                                                                                                                                        #endif                                                                                                                                                                                                                                            
                                                                                                                                                                                                                                               #endif
