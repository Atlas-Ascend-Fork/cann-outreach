// Gcd123 kernel: out = gcd(self, other) over the broadcasted 4D fp16 shape.
//
// The tiling collapses the broadcast problem into outerCount blocks of `inner`
// contiguous output elements; inside one block both inputs advance
// contiguously, so each block is one DataCopyPad per operand. A block is walked
// in `chunkElems`-sized segments and segments are dealt out to AI cores, so a
// plain elementwise tensor (a single block) still fills the whole machine.
//
// gcd itself is computed in the fp32 domain with a branch-free Euclidean loop:
//
//   while b > 0:  (a, b) = (b, a - floor(a / b) * b)
//
// Every lane always executes the same vector instructions; lanes with b == 0
// are pinned by the mask so they keep their current gcd. Inputs are first cast
// to fp32 and abs()'d, which makes the values exact integers (fp16 integers are
// at most 65504 < 2^24, so floor(a/b)*b is exact in fp32).
#include "kernel_operator.h"

#include "../op_host/gcd123_tiling.h"

using namespace AscendC;
using optiling::Gcd123TilingData;

namespace {
constexpr int32_t kDims = 4;
constexpr int32_t kFloatBufNum = 6;
// fp16 integers top out at 65504; the worst-case Euclidean chain below that is
// 23 remainders (verified by scripts/verify_gcd123.py), so 32 leaves head room.
constexpr int32_t kMaxEuclidIters = 32;
}  // namespace

class Gcd123Kernel {
 public:
  __aicore__ inline Gcd123Kernel() {}

  __aicore__ inline void Init(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                              const Gcd123TilingData* tiling) {
    selfGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(self));
    otherGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(other));
    outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out));

    inner_ = tiling->inner;
    segsPerBlock_ = tiling->segsPerBlock;
    totalSegs_ = tiling->totalSegs;
    segPerCore_ = tiling->segPerCore;
    leadingDims_ = tiling->leadingDims;
    chunkElems_ = tiling->chunkElems;
    for (int32_t k = 0; k < kDims; ++k) {
      outShape_[k] = tiling->outShape[k];
      stride0_[k] = tiling->stride0[k];
      stride1_[k] = tiling->stride1[k];
    }
    if (chunkElems_ == 0) {
      chunkElems_ = 1;
    }

    pipe_.InitBuffer(xBuf_, static_cast<uint32_t>(chunkElems_ * sizeof(half)));
    pipe_.InitBuffer(yBuf_, static_cast<uint32_t>(chunkElems_ * sizeof(half)));
    pipe_.InitBuffer(fBuf_, static_cast<uint32_t>(chunkElems_ * kFloatBufNum * sizeof(float)));
    pipe_.InitBuffer(intBuf_, static_cast<uint32_t>(chunkElems_ * sizeof(int32_t)));
    pipe_.InitBuffer(maskBuf_, static_cast<uint32_t>(chunkElems_ * sizeof(uint8_t)));
  }

  __aicore__ inline void Process() {
    const uint32_t start = GetBlockIdx() * segPerCore_;
    if (start >= totalSegs_) {
      return;
    }
    const uint32_t end =
        (segPerCore_ < totalSegs_ - start) ? (start + segPerCore_) : totalSegs_;

    LocalTensor<half> xLocal = xBuf_.Get<half>();
    LocalTensor<half> yLocal = yBuf_.Get<half>();
    // The fp16 result reuses the self staging area: xLocal is dead by the time
    // Compute() casts into it.
    LocalTensor<half> zLocal = xLocal;

    for (uint32_t seg = start; seg < end; ++seg) {
      const uint32_t outer = seg / segsPerBlock_;
      const uint32_t pos = (seg % segsPerBlock_) * chunkElems_;
      uint32_t len = inner_ - pos;
      if (len > chunkElems_) {
        len = chunkElems_;
      }
      const uint32_t srcOff0 = SrcOffset(outer, stride0_);
      const uint32_t srcOff1 = SrcOffset(outer, stride1_);
      CopyIn(srcOff0 + pos, srcOff1 + pos, len, xLocal, yLocal);
      Compute(len, xLocal, yLocal, zLocal);
      CopyOut(outer * inner_ + pos, len, zLocal);
    }
  }

 private:
  // Offset, in input elements, of the first element of output block `outerIdx`.
  // Only the leading dims vary from block to block; the trailing run is the
  // contiguous segment handled inside a block.
  __aicore__ inline uint32_t SrcOffset(uint32_t outerIdx, const uint32_t* strides) const {
    uint32_t idx = outerIdx;
    uint32_t offset = 0;
    for (int32_t k = static_cast<int32_t>(leadingDims_) - 1; k >= 0; --k) {
      const uint32_t dim = outShape_[k];
      offset += (idx % dim) * strides[k];
      idx /= dim;
    }
    return offset;
  }

  __aicore__ inline void CopyIn(uint32_t gmOff0, uint32_t gmOff1, uint32_t len,
                                LocalTensor<half>& xLocal, LocalTensor<half>& yLocal) {
    DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
    DataCopyPadExtParams<half> padParams{false, 0, 0, static_cast<half>(0)};
    DataCopyPad(xLocal, selfGm_[gmOff0], params, padParams);
    DataCopyPad(yLocal, otherGm_[gmOff1], params, padParams);
  }

  __aicore__ inline void Compute(uint32_t len, LocalTensor<half>& xLocal,
                                 LocalTensor<half>& yLocal, LocalTensor<half>& zLocal) {
    LocalTensor<float> fBase = fBuf_.Get<float>();
    LocalTensor<int32_t> qLocal = intBuf_.Get<int32_t>();
    LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();

    LocalTensor<float> work[kFloatBufNum];
    for (int32_t i = 0; i < kFloatBufNum; ++i) {
      work[i] = fBase[i * chunkElems_];
    }

    Cast(work[0], xLocal, RoundMode::CAST_NONE, len);
    Cast(work[1], yLocal, RoundMode::CAST_NONE, len);
    Abs(work[0], work[0], len);
    Abs(work[1], work[1], len);
    // trunc(|x|) == floor(|x|) for the non-negative inputs left after Abs, so
    // fractional or negative inputs are pinned to a well defined integer.
    Cast(qLocal, work[0], RoundMode::CAST_TRUNC, len);
    Cast(work[0], qLocal, RoundMode::CAST_NONE, len);
    Cast(qLocal, work[1], RoundMode::CAST_TRUNC, len);
    Cast(work[1], qLocal, RoundMode::CAST_NONE, len);

    uint32_t base = 0;
    for (int32_t iter = 0; iter < kMaxEuclidIters; ++iter) {
      LocalTensor<float> a = work[base];
      LocalTensor<float> b = work[(base + 1) % kFloatBufNum];
      LocalTensor<float> safe = work[(base + 2) % kFloatBufNum];
      LocalTensor<float> rem = work[(base + 3) % kFloatBufNum];
      LocalTensor<float> nextA = work[(base + 4) % kFloatBufNum];
      LocalTensor<float> nextB = work[(base + 5) % kFloatBufNum];

      // safe = b > 0 ? b : 1, so the division below can never hit zero.
      Maxs(safe, b, 1.0f, len);
      // For fp32 operands the compare result is one byte per element.
      CompareScalar(maskLocal, b, 0.0f, CMPMODE::GT, len);
      Div(rem, a, safe, len);
      Cast(qLocal, rem, RoundMode::CAST_FLOOR, len);
      Cast(rem, qLocal, RoundMode::CAST_NONE, len);
      Mul(rem, rem, safe, len);
      Sub(rem, a, rem, len);  // rem = a mod b, or 0 when b was 0
      Select(nextA, maskLocal, b, a, SELMODE::VSEL_TENSOR_TENSOR_MODE, len);
      Select(nextB, maskLocal, rem, b, SELMODE::VSEL_TENSOR_TENSOR_MODE, len);
      // Lanes are pinned at (gcd, 0) once b reaches 0; the next four buffers
      // are free because every operand above has already been consumed.
      base = (base + 4) % kFloatBufNum;
    }

    Cast(zLocal, work[base], RoundMode::CAST_RINT, len);
  }

  __aicore__ inline void CopyOut(uint32_t gmOff, uint32_t len, LocalTensor<half>& zLocal) {
    DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(half)), 0, 0, 0};
    DataCopyPad(outGm_[gmOff], zLocal, params);
  }

  TPipe pipe_;
  TBuf<TPosition::VECCALC> xBuf_;
  TBuf<TPosition::VECCALC> yBuf_;
  TBuf<TPosition::VECCALC> fBuf_;
  TBuf<TPosition::VECCALC> intBuf_;
  TBuf<TPosition::VECCALC> maskBuf_;

  GlobalTensor<half> selfGm_;
  GlobalTensor<half> otherGm_;
  GlobalTensor<half> outGm_;

  uint32_t outShape_[kDims] = {1, 1, 1, 1};
  uint32_t stride0_[kDims] = {0, 0, 0, 0};
  uint32_t stride1_[kDims] = {0, 0, 0, 0};
  uint32_t inner_ = 1;
  uint32_t segsPerBlock_ = 1;
  uint32_t totalSegs_ = 0;
  uint32_t segPerCore_ = 0;
  uint32_t leadingDims_ = 0;
  uint32_t chunkElems_ = 1;
};

extern "C" __global__ __aicore__ void gcd123(GM_ADDR self, GM_ADDR other, GM_ADDR out,
                                             GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  GET_TILING_DATA(tilingData, tiling);
  Gcd123Kernel op;
  op.Init(self, other, out, &tilingData);
  op.Process();
}
