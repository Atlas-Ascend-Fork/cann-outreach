#ifndef PHOTONGG_LESS_EQUAL_H
#define PHOTONGG_LESS_EQUAL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "less_equal_tiling_data.h"
#include "less_equal_tiling_key.h"
namespace NsLessEqual {
using namespace AscendC;
template <typename T> class LessEqual {
 public:
 __aicore__ inline void Init(GM_ADDR x1,GM_ADDR x2,GM_ADDR y,const LessEqualTilingData* data) {
  const int64_t offset=static_cast<int64_t>(GetBlockIdx())*data->blockFactor;
  length_=offset<data->totalNum ? (data->blockFactor<data->totalNum-offset ? data->blockFactor : data->totalNum-offset) : 0;
  tile_=data->ubFactor;
  if (length_<=0 || tile_<=0) return;
  x1_.SetGlobalBuffer((__gm__ T*)x1+offset,length_);
  x2_.SetGlobalBuffer((__gm__ T*)x2+offset,length_);
  y_.SetGlobalBuffer((__gm__ uint8_t*)y+offset,length_);
  pipe_.InitBuffer(in1_,2,tile_*sizeof(T)); pipe_.InitBuffer(in2_,2,tile_*sizeof(T));
  pipe_.InitBuffer(out_,2,tile_);
  pipe_.InitBuffer(mask_,((tile_+255)/256)*32);
  pipe_.InitBuffer(ones_,tile_*sizeof(T)); pipe_.InitBuffer(zeros_,tile_*sizeof(T));
  pipe_.InitBuffer(selected_,tile_*sizeof(T)); pipe_.InitBuffer(half_,tile_*sizeof(half));
 }
 __aicore__ inline void Process() {
  if (length_<=0 || tile_<=0) return;
  for (int64_t offset=0;offset<length_;offset+=tile_) {
   const uint32_t count=static_cast<uint32_t>(tile_<length_-offset ? tile_ : length_-offset);
   const uint32_t computeCount=(count+127)/128*128;
   auto a=in1_.template AllocTensor<T>(); auto b=in2_.template AllocTensor<T>();
   Duplicate(a,static_cast<T>(0),computeCount); Duplicate(b,static_cast<T>(0),computeCount);
   const auto copyEvent=static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
   SetFlag<HardEvent::V_MTE2>(copyEvent); WaitFlag<HardEvent::V_MTE2>(copyEvent);
   const uint8_t padding=(32/sizeof(T)-count%(32/sizeof(T)))%(32/sizeof(T));
   DataCopyExtParams inputParams{1,static_cast<uint32_t>(count*sizeof(T)),0,0,0};
   DataCopyPadExtParams<T> pad{true,0,padding,0};
   DataCopyPad(a,x1_[offset],inputParams,pad); DataCopyPad(b,x2_[offset],inputParams,pad);
   in1_.EnQue(a); in2_.EnQue(b); a=in1_.template DeQue<T>(); b=in2_.template DeQue<T>();
   auto out=out_.template AllocTensor<uint8_t>(); auto mask=mask_.template Get<uint8_t>();
   auto ones=ones_.template Get<T>(); auto zeros=zeros_.template Get<T>(); auto selected=selected_.template Get<T>();
   Compare(mask,a,b,CMPMODE::LE,computeCount);
   Duplicate(ones,static_cast<T>(1),computeCount); Duplicate(zeros,static_cast<T>(0),computeCount);
   PipeBarrier<PIPE_V>();
   Select(selected,mask,ones,zeros,SELMODE::VSEL_TENSOR_TENSOR_MODE,computeCount);
   PipeBarrier<PIPE_V>();
   if constexpr (sizeof(T)==4) {
    auto halfValue=half_.template Get<half>();
    Cast(halfValue,selected,RoundMode::CAST_RINT,count); PipeBarrier<PIPE_V>();
    Cast(out,halfValue,RoundMode::CAST_NONE,count);
   } else { Cast(out,selected,RoundMode::CAST_NONE,count); }
   out_.EnQue(out); in1_.FreeTensor(a); in2_.FreeTensor(b);
   out=out_.template DeQue<uint8_t>();
   DataCopyExtParams outputParams{1,count,0,0,0}; DataCopyPad(y_[offset],out,outputParams);
   out_.FreeTensor(out);
  }
 }
 private:
 TPipe pipe_; TQue<QuePosition::VECIN,2> in1_,in2_; TQue<QuePosition::VECOUT,2> out_;
 TBuf<TPosition::VECCALC> mask_,ones_,zeros_,selected_,half_;
 GlobalTensor<T> x1_,x2_; GlobalTensor<uint8_t> y_;
 int64_t length_=0,tile_=0;
};
}
#endif
