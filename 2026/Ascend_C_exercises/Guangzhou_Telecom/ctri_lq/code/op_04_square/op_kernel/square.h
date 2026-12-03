 /*!
   * \file square.h
   * \brief Square 算子 kernel 类定义
   */

  #ifndef SQUARE_H
  #define SQUARE_H

  #include "kernel_operator.h"
  #include "kernel_tiling/kernel_tiling.h"
  #include "square_tiling_data.h"
  #include "square_tiling_key.h"

  namespace NsSquare {

  using namespace AscendC;

  constexpr int32_t BUFFER_NUM = 2;

  template <typename T>
  class Square {
  public:
      __aicore__ inline Square(){};

      __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData);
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
  __aicore__ inline void Square<T>::Init(GM_ADDR x, GM_ADDR y, const SquareTilingData* tilingData)
  {
      // 当前核负责的元素区间：[blockFactor * blockIdx, +blockLength_)
      int64_t blockIdx = AscendC::GetBlockIdx();
      int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
      if (remainderLength < 0) {
          remainderLength = 0;
      }
      blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor :
  remainderLength;
      ubLength_ = tilingData->ubFactor;

      inputGMX.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * blockIdx, blockLength_);
      outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * blockIdx, blockLength_);

      pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
      pipe.InitBuffer(outputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
  }

  template <typename T>
  __aicore__ inline void Square<T>::CopyIn(int64_t progress, int64_t currentNum)
  {
      LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
      DataCopyExtParams copyParams;
      copyParams.blockCount = 1;
      copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
      copyParams.srcStride = 0;
      copyParams.dstStride = 0;
      copyParams.rsv = 0;
      DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
      DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams, padParams);
      inputQueueX.EnQue(xLocal);
  }

  template <typename T>
  __aicore__ inline void Square<T>::Compute(int64_t currentNum)
  {
      LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
      LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();
      // y = x * x，Mul 的两个源操作数同址（src0 == src1）
      Mul(yLocal, xLocal, xLocal, static_cast<int32_t>(currentNum));
      outputQueueY.template EnQue<T>(yLocal);
      inputQueueX.FreeTensor(xLocal);
  }

  template <typename T>
  __aicore__ inline void Square<T>::CopyOut(int64_t progress, int64_t currentNum)
  {
      LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
      DataCopyExtParams copyParams;
      copyParams.blockCount = 1;
      copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
      copyParams.srcStride = 0;
      copyParams.dstStride = 0;
      copyParams.rsv = 0;
      DataCopyPad(outputGMY[progress * ubLength_], yLocal, copyParams);
      outputQueueY.FreeTensor(yLocal);
  }

  template <typename T>
  __aicore__ inline void Square<T>::Process()
  {
      if (blockLength_ <= 0) {
          return;
      }
      int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
      for (int64_t i = 0; i < loopCount; i++) {
          int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
          CopyIn(i, currentNum);
          Compute(currentNum);
          CopyOut(i, currentNum);
      }
  }

  } // namespace NsSquare
  #endif // SQUARE_H
