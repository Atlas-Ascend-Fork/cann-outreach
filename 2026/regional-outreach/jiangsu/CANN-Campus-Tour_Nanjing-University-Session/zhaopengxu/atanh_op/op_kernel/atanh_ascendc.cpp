/**
 * @file atanh_ascendc.cpp
 * @brief atanh 算子 AscendC kernel 实现
 *
 * 数学定义：atanh(x) = 0.5 * ln((1 + x) / (1 - x))，x ∈ (-1, 1)
 *
 * 逐 tile 计算流程（全程 fp32 中间计算，最后转回 fp16 输出）：
 *   1. DataCopy : GM(fp16)  -> UB tIn
 *   2. Cast     : tIn(fp16) -> tA(fp32)
 *   3. Add      : tB = 1 + tA
 *   4. Sub      : tA = 1 - tA     （in-place）
 *   5. Div      : tB = tB / tA     （in-place）
 *   6. Log      : tB = ln(tB)      （in-place）
 *   7. Mul      : tB = tB * 0.5    （in-place）
 *   8. Cast     : tB(fp32)  -> tOut(fp16)
 *   9. DataCopy : tOut      -> GM(fp16)
 *
 * 入口函数名小写 atanh，与算子名 Atanh 对应（CANN 自定义算子约定）。
 */
#include "kernel_operator.h"
#include "math.h"

#include "atanh_tiling.h"

using namespace AscendC;
using namespace AscendC::TPosition;

namespace {
constexpr TPosition::MemType GM = TPosition::MemType::GM;
constexpr TPosition::MemType UB = TPosition::MemType::UB;

// buffer id 必须与 op_host/atanh_tiling.cpp 中 TilingASC::SetBuffer 声明一致
constexpr uint32_t BUFFER_IN   = 1;  // fp16 输入 tile（GM + UB）
constexpr uint32_t BUFFER_OUT  = 2;  // fp16 输出 tile（GM + UB）
constexpr uint32_t BUFFER_A    = 3;  // fp32：x / (1 - x)
constexpr uint32_t BUFFER_B    = 4;  // fp32：(1 + x) / ratio / log / *0.5
constexpr uint32_t BUFFER_ONE  = 5;  // fp32 常量 1.0
constexpr uint32_t BUFFER_HALF = 6;  // fp32 常量 0.5
}  // namespace

class Atanh {
 public:
  __aicore__ inline Atanh() {}

  __aicore__ inline void Init(const TPipe *pipe, const int32_t blockCount, const int32_t blockLen,
                              const int32_t totalLen) {
    blockCount_ = blockCount;
    blockLen_ = blockLen;
    totalLen_ = totalLen;
    blockDim_ = GetBlockDim();

    gIn.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pipe->GetBuffer<GM>(BUFFER_IN)));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(pipe->GetBuffer<GM>(BUFFER_OUT)));

    tIn.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_IN));
    tOut.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_OUT));
    tA.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_A));
    tB.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_B));
    tOne.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_ONE));
    tHalf.SetBuffer<UB>(pipe->GetBuffer<UB>(BUFFER_HALF));

    // 常量（长度为 1，参与二元运算时按广播处理）
    tOne.SetShape({1});
    tHalf.SetShape({1});
    tOne[0] = 1.0f;
    tHalf[0] = 0.5f;
  }

  __aicore__ inline void Process(const TPipe *pipe) {
    const int32_t lastLen = totalLen_ - (blockCount_ - 1) * blockLen_;
    for (int32_t i = GetBlockIdx(); i < blockCount_; i += blockDim_) {
      const int32_t len = (i == blockCount_ - 1) ? lastLen : blockLen_;

      // 每个 tile 重新声明 shape（末块可能不足一个完整 tile）
      tIn.SetShape({len});
      tOut.SetShape({len});
      tA.SetShape({len});
      tB.SetShape({len});

      pipe->ClearBuffer<GM>(BUFFER_IN);
      pipe->ClearBuffer<GM>(BUFFER_OUT);
      pipe->ClearBuffer<UB>(BUFFER_A);
      pipe->ClearBuffer<UB>(BUFFER_B);

      // 1. 读取输入
      DataCopy(tIn, gIn + i * blockLen_, len);
      pipe->FinishAll<CopyIn>();

      // 2~7. fp32 中间计算
      Cast(tA, tIn);  // fp16 -> fp32
      pipe->FinishAll<Calculate>();
      Add(tB, tOne, tA);  // tB = 1 + x
      pipe->FinishAll<Calculate>();
      Sub(tA, tOne, tA);  // tA = 1 - x
      pipe->FinishAll<Calculate>();
      Div(tB, tB, tA);  // tB = (1 + x) / (1 - x)
      pipe->FinishAll<Calculate>();
      Log(tB, tB);  // tB = ln(tB)
      pipe->FinishAll<Calculate>();
      Mul(tB, tB, tHalf);  // tB = 0.5 * ln(tB)
      pipe->FinishAll<Calculate>();

      // 8. 转回 fp16
      Cast(tOut, tB);
      pipe->FinishAll<Calculate>();

      // 9. 写回输出
      DataCopy(gOut + i * blockLen_, tOut, len);
      pipe->FinishAll<CopyOut>();
    }
  }

 private:
  Tensor gIn;
  Tensor gOut;
  Tensor tIn;
  Tensor tOut;
  Tensor tA;
  Tensor tB;
  Tensor tOne;
  Tensor tHalf;
  int32_t blockCount_;
  int32_t blockLen_;
  int32_t totalLen_;
  int32_t blockDim_;
};

extern "C" __aicore__ void atanh(void *tempSpace, void *workspace, const uint32_t tilingConstSize,
                                 const uint8_t *tilingConst) {
  TPipe pipe;
  const auto *tiling = reinterpret_cast<const AtanhTilingData *>(tilingConst);
  Atanh op;
  op.Init(&pipe, tiling->blockCount, tiling->blockLen, tiling->totalLen);
  op.Process(&pipe);
}
