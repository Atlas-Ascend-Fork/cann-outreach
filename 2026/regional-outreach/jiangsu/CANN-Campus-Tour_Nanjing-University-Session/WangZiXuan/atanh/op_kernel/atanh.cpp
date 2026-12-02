/**
 * atanh 算子 Kernel 侧实现。
 *
 * 计算公式：y = atanh(x) = 0.5 * ln((1 + x) / (1 - x))
 * 实现方式：将 float16 输入转为 float32 计算，保证精度后再转回 float16。
 * 多核切分：按 blockIdx 取各自的 chunk，chunk 内按 tileLength 分块，
 *           尾块使用 DataCopyPad 处理非对齐长度。
 */
#include "kernel_operator.h"

#include "../op_host/atanh_tiling.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲

class KernelAtanh {
 public:
  __aicore__ inline KernelAtanh() {}

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling) {
    const __gm__ AtanhTilingData *td =
        reinterpret_cast<const __gm__ AtanhTilingData *>(tiling);
    this->totalLength = td->totalLength;
    this->chunkLength = td->chunkLength;
    this->tileLength = td->tileLength;

    // 当前核处理的数据区间 [start, start + dataLen)
    uint32_t start = GetBlockIdx() * chunkLength;
    this->dataLen = (start >= totalLength)
                        ? 0
                        : (totalLength - start < chunkLength
                               ? totalLength - start
                               : chunkLength);

    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), totalLength);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, tileLength * sizeof(half));
    pipe.InitBuffer(bufXf, tileLength * sizeof(float));
    pipe.InitBuffer(bufT1, tileLength * sizeof(float));
    pipe.InitBuffer(bufT2, tileLength * sizeof(float));
  }

  __aicore__ inline void Process() {
    if (dataLen == 0) {
      return;
    }
    uint32_t fullTiles = dataLen / tileLength;
    for (uint32_t i = 0; i < fullTiles; ++i) {
      CopyIn(i * tileLength, tileLength);
      Compute(tileLength);
      CopyOut(i * tileLength, tileLength);
    }
    uint32_t tail = dataLen - fullTiles * tileLength;
    if (tail > 0) {  // 尾块：非对齐长度，用 DataCopyPad 搬运
      CopyIn(fullTiles * tileLength, tail);
      Compute(tail);
      CopyOut(fullTiles * tileLength, tail);
    }
  }

 private:
  __aicore__ inline void CopyIn(uint32_t offset, uint32_t len) {
    LocalTensor<half> xLocal = inQueueX.AllocTensor<half>();
    DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
    DataCopyPad(xLocal, xGm[offset], params);
    inQueueX.EnQue(xLocal);
  }

  __aicore__ inline void Compute(uint32_t len) {
    LocalTensor<half> xLocal = inQueueX.DeQue<half>();
    LocalTensor<half> yLocal = outQueueY.AllocTensor<half>();
    LocalTensor<float> xF = bufXf.Get<float>();
    LocalTensor<float> t1 = bufT1.Get<float>();
    LocalTensor<float> t2 = bufT2.Get<float>();

    // float16 -> float32
    Cast(xF, xLocal, RoundMode::CAST_NONE, len);
    Adds(t1, xF, 1.0f, len);   // t1 = 1 + x
    Adds(t2, xF, -1.0f, len);  // t2 = 1 - x
    Div(t1, t1, t2, len);      // t1 = (1 + x) / (1 - x)
    Ln(t1, t1, len);           // t1 = ln(t1)
    Muls(t1, t1, 0.5f, len);   // t1 = 0.5 * ln(t1)
    // float32 -> float16
    Cast(yLocal, t1, RoundMode::CAST_RINT, len);

    outQueueY.EnQue<half>(yLocal);
    inQueueX.FreeTensor(xLocal);
  }

  __aicore__ inline void CopyOut(uint32_t offset, uint32_t len) {
    LocalTensor<half> yLocal = outQueueY.DeQue<half>();
    DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
    DataCopyPad(yGm[offset], yLocal, params);
    outQueueY.FreeTensor(yLocal);
  }

 private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
  TBuf<TPosition::VECCALC> bufXf;
  TBuf<TPosition::VECCALC> bufT1;
  TBuf<TPosition::VECCALC> bufT2;

  GlobalTensor<half> xGm;
  GlobalTensor<half> yGm;

  uint32_t totalLength = 0;
  uint32_t chunkLength = 0;
  uint32_t tileLength = 0;
  uint32_t dataLen = 0;
};

extern "C" __global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y,
                                            GM_ADDR tiling) {
  KernelAtanh op;
  op.Init(x, y, tiling);
  op.Process();
}
