#ifndef LEAKYRELU_H
#define LEAKYRELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"
namespace NsLeakyrelu {
using namespace AscendC;
template <typename T> class Leakyrelu {
public:
 __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const LeakyreluTilingData* tiling) {
  const uint32_t blockLength = (tiling->totalLength + GetBlockNum() - 1) / GetBlockNum();
  const uint32_t start = GetBlockIdx() * blockLength;
  length_ = start < tiling->totalLength ? ((tiling->totalLength - start) < blockLength ? tiling->totalLength - start : blockLength) : 0;
  const uint32_t rawTile = (blockLength + tiling->tileNum - 1) / tiling->tileNum;
  const uint32_t alignment = 32 / sizeof(T);
  tileLength_ = ((rawTile + alignment - 1) / alignment) * alignment;
  tileNum_ = (length_ + tileLength_ - 1) / tileLength_;
  slope_ = tiling->negativeSlope;
  input_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x) + start, length_);
  output_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y) + start, length_);
  pipe_.InitBuffer(inQueue_, 1, tileLength_ * sizeof(T));
  pipe_.InitBuffer(outQueue_, 1, tileLength_ * sizeof(T));
  pipe_.InitBuffer(zeroBuf_, tileLength_ * sizeof(float));
  pipe_.InitBuffer(negativeBuf_, tileLength_ * sizeof(float));
  pipe_.InitBuffer(floatXBuf_, tileLength_ * sizeof(float));
  pipe_.InitBuffer(floatYBuf_, tileLength_ * sizeof(float));
 }
 __aicore__ inline void Process() {
  for (uint32_t i = 0; i < tileNum_; ++i) { CopyIn(i); Compute(i); CopyOut(i); }
 }
private:
 __aicore__ inline uint32_t Count(uint32_t index) const {
  const uint32_t left = length_ - index * tileLength_;
  return left < tileLength_ ? left : tileLength_;
 }
 __aicore__ inline void CopyIn(uint32_t index) {
  LocalTensor<T> x = inQueue_.AllocTensor<T>();
  const uint32_t count = Count(index);
  DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(T)), 0, 0};
  DataCopyPad(x, input_[index * tileLength_], params, {false, 0, 0, 0});
  inQueue_.EnQue(x);
 }
 __aicore__ inline void Compute(uint32_t index) {
  const uint32_t count = Count(index);
  LocalTensor<T> x = inQueue_.DeQue<T>();
  LocalTensor<T> y = outQueue_.AllocTensor<T>();
  LocalTensor<float> zero = zeroBuf_.Get<float>();
  LocalTensor<float> negative = negativeBuf_.Get<float>();
  Duplicate(zero, 0.0f, tileLength_);
  if constexpr (sizeof(T) == 2) {
   LocalTensor<float> floatX = floatXBuf_.Get<float>();
   LocalTensor<float> floatY = floatYBuf_.Get<float>();
   Cast(floatX, x, RoundMode::CAST_NONE, count);
   Max(floatY, floatX, zero, count);
   Min(negative, floatX, zero, count);
   Muls(negative, negative, slope_, count);
   Add(floatY, floatY, negative, count);
   Cast(y, floatY, RoundMode::CAST_RINT, count);
  } else {
   Max(y, x, zero, count);
   Min(negative, x, zero, count);
   Muls(negative, negative, slope_, count);
   Add(y, y, negative, count);
  }
  outQueue_.EnQue(y);
  inQueue_.FreeTensor(x);
 }
 __aicore__ inline void CopyOut(uint32_t index) {
  LocalTensor<T> y = outQueue_.DeQue<T>();
  const uint32_t count = Count(index);
  DataCopyParams params{1, static_cast<uint16_t>(count * sizeof(T)), 0, 0};
  DataCopyPad(output_[index * tileLength_], y, params);
  outQueue_.FreeTensor(y);
 }
 TPipe pipe_;
 TQue<QuePosition::VECIN, 1> inQueue_;
 TQue<QuePosition::VECOUT, 1> outQueue_;
 TBuf<QuePosition::VECCALC> zeroBuf_;
 TBuf<QuePosition::VECCALC> negativeBuf_;
 TBuf<QuePosition::VECCALC> floatXBuf_;
 TBuf<QuePosition::VECCALC> floatYBuf_;
 GlobalTensor<T> input_;
 GlobalTensor<T> output_;
 uint32_t length_ = 0;
 uint32_t tileLength_ = 0;
 uint32_t tileNum_ = 0;
 float slope_ = 0.01f;
};
}
#endif
