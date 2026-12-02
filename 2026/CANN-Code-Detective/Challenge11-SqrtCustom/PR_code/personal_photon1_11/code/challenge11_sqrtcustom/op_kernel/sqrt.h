#ifndef PHOTONGG_SQRT_H
#define PHOTONGG_SQRT_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sqrt_tiling_data.h"
#include "sqrt_tiling_key.h"
namespace NsSqrt {
using namespace AscendC;
template <typename T> class Sqrt {
 public:
 __aicore__ inline void Init(GM_ADDR x,GM_ADDR y,const SqrtTilingData* data) {
  const int64_t offset=static_cast<int64_t>(GetBlockIdx())*data->blockFactor;
  length_=offset<data->totalNum ? (data->blockFactor<data->totalNum-offset ? data->blockFactor : data->totalNum-offset) : 0;
  tile_=data->ubFactor;
  if (length_<=0 || tile_<=0) return;
  x_.SetGlobalBuffer((__gm__ T*)x+offset,length_);
  y_.SetGlobalBuffer((__gm__ T*)y+offset,length_);
  pipe_.InitBuffer(in_,2,(tile_*sizeof(T)+31)/32*32);
  pipe_.InitBuffer(out_,2,(tile_*sizeof(T)+31)/32*32);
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
   AscendC::Sqrt(output,input,count);
   out_.EnQue(output); in_.FreeTensor(input);
   output=out_.template DeQue<T>();
   DataCopyPad(y_[offset],output,params);
   out_.FreeTensor(output);
  }
 }
 private:
 TPipe pipe_;
 TQue<QuePosition::VECIN,2> in_;
 TQue<QuePosition::VECOUT,2> out_;
 GlobalTensor<T> x_,y_;
 int64_t length_=0,tile_=0;
};
}
#endif
