#ifndef PHOTONGG_LEAKYRELU_H
#define PHOTONGG_LEAKYRELU_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leakyrelu_tiling_data.h"
#include "leakyrelu_tiling_key.h"
namespace NsLeakyrelu {
using namespace AscendC;
template <typename T> class Leakyrelu {
 public:
 __aicore__ inline void Init(GM_ADDR x,GM_ADDR y,const LeakyreluTilingData* data) {
  const int64_t offset=static_cast<int64_t>(GetBlockIdx())*data->blockFactor;
  length_=offset<data->totalNum ? (data->blockFactor<data->totalNum-offset ? data->blockFactor : data->totalNum-offset) : 0;
  tile_=data->ubFactor; slope_=data->negativeSlope;
  if (length_<=0 || tile_<=0) return;
  x_.SetGlobalBuffer((__gm__ T*)x+offset,length_);
  y_.SetGlobalBuffer((__gm__ T*)y+offset,length_);
  pipe_.InitBuffer(in_,2,tile_*sizeof(T));
  pipe_.InitBuffer(out_,2,tile_*sizeof(T));
  pipe_.InitBuffer(workIn_,tile_*sizeof(float));
  pipe_.InitBuffer(workNeg_,tile_*sizeof(float));
  pipe_.InitBuffer(workOut_,tile_*sizeof(float));
 }
 __aicore__ inline void Process() {
  if (length_<=0 || tile_<=0) return;
  for (int64_t offset=0; offset<length_; offset+=tile_) {
   const uint32_t count=static_cast<uint32_t>(tile_<length_-offset ? tile_ : length_-offset);
   auto input=in_.template AllocTensor<T>();
   const uint8_t padding=(32/sizeof(T)-count%(32/sizeof(T)))%(32/sizeof(T));
   DataCopyExtParams params{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
   DataCopyPadExtParams<T> pad{true,0,padding,0};
   DataCopyPad(input,x_[offset],params,pad);
   in_.EnQue(input);
   input=in_.template DeQue<T>();
   auto output=out_.template AllocTensor<T>();
   auto workInput=workIn_.Get<float>();
   auto workNegative=workNeg_.Get<float>();
   auto workOutput=workOut_.Get<float>();
   if constexpr (sizeof(T)==2) Cast(workInput,input,RoundMode::CAST_NONE,count);
   else Adds(workInput,input,0.0f,count);
   PipeBarrier<PIPE_V>();
   Maxs(workOutput,workInput,0.0f,count);
   Mins(workNegative,workInput,0.0f,count);
   PipeBarrier<PIPE_V>();
   Muls(workNegative,workNegative,slope_,count);
   PipeBarrier<PIPE_V>();
   Add(workOutput,workOutput,workNegative,count);
   PipeBarrier<PIPE_V>();
   if constexpr (sizeof(T)==2) Cast(output,workOutput,RoundMode::CAST_RINT,count);
   else Adds(output,workOutput,0.0f,count);
   out_.EnQue(output); in_.FreeTensor(input);
   output=out_.template DeQue<T>();
   DataCopyPad(y_[offset],output,params);
   out_.FreeTensor(output);
  }
 }
 private:
 TPipe pipe_;
 TBuf<QuePosition::VECCALC> workIn_,workNeg_,workOut_;
 float slope_=0.01f;
 TQue<QuePosition::VECIN,2> in_;
 TQue<QuePosition::VECOUT,2> out_;
 GlobalTensor<T> x_,y_;
 int64_t length_=0,tile_=0;
};
}
#endif
