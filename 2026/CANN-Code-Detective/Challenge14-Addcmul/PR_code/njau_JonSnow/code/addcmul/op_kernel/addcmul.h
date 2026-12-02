/*!
 * ile addcmul.h
  * rief Addcmul 算子 kernel 类定义
   *
    * 计算公式：y = input + value * x1 * x2
     * 三输入算子：三条 VECIN 队列的流水编排 + 两块临时 Tensor 完成 Mul/Muls/Add 复合计算
      */

      #ifndef ADDCMUL_H
      #define ADDCMUL_H

      #include "kernel_operator.h"
      #include "kernel_tiling/kernel_tiling.h"
      #include "addcmul_tiling_data.h"
      #include "addcmul_tiling_key.h"

      namespace NsAddcmul {

      using namespace AscendC;

      constexpr int32_t BUFFER_NUM = 1; // 每队列 buffer 块数

      template <typename DT_X>
      class Addcmul {
      public:
      __aicore__ inline Addcmul() {}

      __aicore__ inline void Init(GM_ADDR input, GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const AddcmulTilingData* tilingData)
      {
      // 属性 value 经 tilingData 下发到 kernel 侧
      this->value = tilingData->value;
      // 每核处理的数据长度（多核并行）
      this->blockLength = tilingData->totalLength / AscendC::GetBlockNum();
      this->tileNum = tilingData->tileNum;
      // 单核内每块处理的元素数
      this->tileLength = this->blockLength / this->tileNum;

      // 四个 GlobalTensor 的每核起始地址（多核切分）
      inputGMIn.SetGlobalBuffer((__gm__ DT_X*)input + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
      inputGMX1.SetGlobalBuffer((__gm__ DT_X*)x1 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
      inputGMX2.SetGlobalBuffer((__gm__ DT_X*)x2 + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);
      outputGMY.SetGlobalBuffer((__gm__ DT_X*)y + this->blockLength * AscendC::GetBlockIdx(), this->blockLength);

      // 为三条输入队列、一条输出队列分配 UB 内存
      pipe.InitBuffer(inputQueueIn, BUFFER_NUM, this->tileLength * sizeof(DT_X));
      pipe.InitBuffer(inputQueueX1, BUFFER_NUM, this->tileLength * sizeof(DT_X));
      pipe.InitBuffer(inputQueueX2, BUFFER_NUM, this->tileLength * sizeof(DT_X));
      pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileLength * sizeof(DT_X));
      // 复合计算所需的两块临时 Tensor
      pipe.InitBuffer(tmpBuf1, this->tileLength * sizeof(DT_X));
      pipe.InitBuffer(tmpBuf2, this->tileLength * sizeof(DT_X));
      }

      __aicore__ inline void Process()
      {
      // 循环次数 = tileNum * BUFFER_NUM
      int32_t loopCount = this->tileNum * BUFFER_NUM;
      for (int32_t i = 0; i < loopCount; i++) {
      CopyIn(i);
      Compute();
      CopyOut(i);
      }
      }

      private:
      __aicore__ inline void CopyIn(int32_t progress)
      {
      LocalTensor<DT_X> inLocal = inputQueueIn.AllocTensor<DT_X>();
      LocalTensor<DT_X> x1Local = inputQueueX1.AllocTensor<DT_X>();
      LocalTensor<DT_X> x2Local = inputQueueX2.AllocTensor<DT_X>();
      DataCopy(inLocal, inputGMIn[progress * this->tileLength], this->tileLength);
      DataCopy(x1Local, inputGMX1[progress * this->tileLength], this->tileLength);
      DataCopy(x2Local, inputGMX2[progress * this->tileLength], this->tileLength);
      inputQueueIn.EnQue(inLocal);
      inputQueueX1.EnQue(x1Local);
      inputQueueX2.EnQue(x2Local);
      }

      __aicore__ inline void Compute()
      {
      LocalTensor<DT_X> inLocal = inputQueueIn.DeQue<DT_X>();
      LocalTensor<DT_X> x1Local = inputQueueX1.DeQue<DT_X>();
      LocalTensor<DT_X> x2Local = inputQueueX2.DeQue<DT_X>();
      LocalTensor<DT_X> yLocal = outputQueueY.AllocTensor<DT_X>();
      LocalTensor<DT_X> tmp1 = tmpBuf1.Get<DT_X>();
      LocalTensor<DT_X> tmp2 = tmpBuf2.Get<DT_X>();

      // tmp1 = x1 * x2; tmp2 = value * tmp1; y = input + tmp2
      AscendC::Mul(tmp1, x1Local, x2Local, this->tileLength);
      AscendC::Muls(tmp2, tmp1, static_cast<DT_X>(this->value), this->tileLength);
      AscendC::Add(yLocal, inLocal, tmp2, this->tileLength);

      outputQueueY.EnQue<DT_X>(yLocal);
      inputQueueIn.FreeTensor(inLocal);
      inputQueueX1.FreeTensor(x1Local);
      inputQueueX2.FreeTensor(x2Local);
      }

      __aicore__ inline void CopyOut(int32_t progress)
      {
      LocalTensor<DT_X> yLocal = outputQueueY.DeQue<DT_X>();
      DataCopy(outputGMY[progress * this->tileLength], yLocal, this->tileLength);
      outputQueueY.FreeTensor(yLocal);
      }

      private:
      TPipe pipe;
      TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueIn;
      TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX1;
      TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX2;
      TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;
      TBuf<QuePosition::VECCALC> tmpBuf1;
      TBuf<QuePosition::VECCALC> tmpBuf2;

      GlobalTensor<DT_X> inputGMIn;
      GlobalTensor<DT_X> inputGMX1;
      GlobalTensor<DT_X> inputGMX2;
      GlobalTensor<DT_X> outputGMY;

      float value;          // 乘积缩放系数
      uint32_t blockLength; // 每核处理的元素数
      uint32_t tileNum;     // 单核内分块数
      uint32_t tileLength;  // 单核内每块元素数
      };

      } // namespace NsAddcmul
      #endif // ADDCMUL_H
      