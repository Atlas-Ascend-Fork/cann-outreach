  /*!
   * \file logaddexp.h
   * \brief Logaddexp 算子 kernel 类定义
   */

  #ifndef LOGADDEXP_H
  #define LOGADDEXP_H

  #include "kernel_operator.h"
  #include "kernel_tiling/kernel_tiling.h"
  #include "logaddexp_tiling_data.h"
  #include "logaddexp_tiling_key.h"

  namespace NsLogaddexp {

  using namespace AscendC;

  constexpr int32_t BUFFER_NUM = 2;

  template <typename T>
  class Logaddexp {
  public:
      __aicore__ inline Logaddexp(){};

      __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData);
      __aicore__ inline void Process();

  private:
      __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
      __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
      __aicore__ inline void Compute(int64_t currentNum);

  private:
      TPipe pipe;
      TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
      TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
      TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
      TBuf<TPosition::VECCALC> tempBuf;

      GlobalTensor<T> inputGMX;
      GlobalTensor<T> inputGMY;
      GlobalTensor<T> outputGMZ;

      int64_t blockLength_ = 0;
      int64_t ubLength_ = 0;
  };

  template <typename T>
  __aicore__ inline void Logaddexp<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LogaddexpTilingData* tilingData)
  {
      ubLength_ = tilingData->ubFactor;
      if (ubLength_ <= 0) {
          ubLength_ = 1;
      }

      const int64_t totalNum = tilingData->totalNum;
      const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
      const int64_t offset = blockIdx * tilingData->blockFactor;
      int64_t remain = totalNum - offset;
      if (remain < 0) {
          remain = 0;
      }
      blockLength_ = (tilingData->blockFactor < remain) ? tilingData->blockFactor : remain;

      const uint32_t bufBytes = static_cast<uint32_t>(ubLength_ * sizeof(T));
      pipe.InitBuffer(inputQueueX, BUFFER_NUM, bufBytes);
      pipe.InitBuffer(inputQueueY, BUFFER_NUM, bufBytes);
      pipe.InitBuffer(outputQueueZ, BUFFER_NUM, bufBytes);
      pipe.InitBuffer(tempBuf, bufBytes);

      inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + offset, blockLength_);
      inputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + offset, blockLength_);
      outputGMZ.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z) + offset, blockLength_);
  }

  template <typename T>
  __aicore__ inline void Logaddexp<T>::CopyIn(int64_t progress, int64_t currentNum)
  {
      LocalTensor<T> localX = inputQueueX.AllocTensor<T>();
      LocalTensor<T> localY = inputQueueY.AllocTensor<T>();

      // 切分按 32B 对齐，仅尾块可能不对齐；对齐块走 DataCopy 快路径
      constexpr int64_t ALIGN_ELEMS = 32 / static_cast<int64_t>(sizeof(T));
      if ((progress % ALIGN_ELEMS) == 0 && (currentNum % ALIGN_ELEMS) == 0) {
          const uint32_t calCount = static_cast<uint32_t>(currentNum);
          DataCopy(localX, inputGMX[progress], calCount);
          DataCopy(localY, inputGMY[progress], calCount);
      } else {
          DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
          DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
          DataCopyPad(localX, inputGMX[progress], copyParams, padParams);
          DataCopyPad(localY, inputGMY[progress], copyParams, padParams);
      }

      inputQueueX.EnQue(localX);
      inputQueueY.EnQue(localY);
  }

  template <typename T>
  __aicore__ inline void Logaddexp<T>::Compute(int64_t currentNum)
  {
      LocalTensor<T> localX = inputQueueX.DeQue<T>();
      LocalTensor<T> localY = inputQueueY.DeQue<T>();
      LocalTensor<T> localZ = outputQueueZ.AllocTensor<T>();
      LocalTensor<T> localTmp = tempBuf.Get<T>();

      const int32_t calCount = static_cast<int32_t>(currentNum);

      // 数值稳定形式: z = m + log(1 + exp(s - m)), m = max(x, y), s = min(x, y)
      // s - m == -|x - y| 恒 <= 0，exp 不会上溢；直接计算 log(exp(x) + exp(y)) 会溢出
      // Max/Min/Sub/Exp/Adds/Log/Add 共 7 次向量访存，比 Abs+Muls 方案少一次
      Max(localZ, localX, localY, calCount);
      Min(localTmp, localX, localY, calCount);
      Sub(localTmp, localTmp, localZ, calCount);
      Exp(localTmp, localTmp, calCount);
      Adds(localTmp, localTmp, static_cast<T>(1), calCount);
      Log(localTmp, localTmp, calCount);
      Add(localZ, localZ, localTmp, calCount);

      inputQueueX.FreeTensor(localX);
      inputQueueY.FreeTensor(localY);
      outputQueueZ.EnQue(localZ);
  }

  template <typename T>
  __aicore__ inline void Logaddexp<T>::CopyOut(int64_t progress, int64_t currentNum)
  {
      LocalTensor<T> localZ = outputQueueZ.DeQue<T>();
      constexpr int64_t ALIGN_ELEMS = 32 / static_cast<int64_t>(sizeof(T));
      if ((progress % ALIGN_ELEMS) == 0 && (currentNum % ALIGN_ELEMS) == 0) {
          DataCopy(outputGMZ[progress], localZ, static_cast<uint32_t>(currentNum));
      } else {
          DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
          DataCopyPad(outputGMZ[progress], localZ, copyParams);
      }
      outputQueueZ.FreeTensor(localZ);
  }

  template <typename T>
  __aicore__ inline void Logaddexp<T>::Process()
  {
      if (blockLength_ <= 0) {
          return;
      }
      int64_t progress = 0;
      while (progress < blockLength_) {
          int64_t currentNum = blockLength_ - progress;
          if (currentNum > ubLength_) {
              currentNum = ubLength_;
          }
          CopyIn(progress, currentNum);
          Compute(currentNum);
          CopyOut(progress, currentNum);
          progress += currentNum;
      }
  }

  } // namespace NsLogaddexp
  #endif // LOGADDEXP_H