#ifndef SOFTMAX_H
#define SOFTMAX_H
#include "kernel_operator.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"
namespace NsSoftmax {
using namespace AscendC;
template<class T> class Softmax {
 TPipe pipe;
 TBuf<TPosition::VECCALC> inputBuf,outputBuf,valueBuf,maxBuf,sumBuf,scratchBuf,reduceBuf;
 GlobalTensor<T> x,y;
 LocalTensor<T> input,output;
 LocalTensor<float> value,maximum,sum,scratch,reduced;
 int64_t axis,inner,tile,tasks,outer;
 __aicore__ inline int64_t Min(int64_t a,int64_t b){return a<b?a:b;}
 __aicore__ inline void Sync(){PipeBarrier<PIPE_ALL>();}
 __aicore__ inline void Load(int64_t offset,uint32_t n){
  DataCopyExtParams p{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
  DataCopyPadExtParams<T> pad{false,0,0,0};
  DataCopyPad(input,x[offset],p,pad); Sync();
  if constexpr(sizeof(T)==sizeof(float)) Adds(value,input.template ReinterpretCast<float>(),0.0f,n);
  else Cast(value,input,RoundMode::CAST_NONE,n);
  Sync();
 }
 __aicore__ inline void Store(int64_t offset,uint32_t n){
  if constexpr(sizeof(T)==sizeof(float)) Adds(output.template ReinterpretCast<float>(),value,0.0f,n);
  else Cast(output,value,RoundMode::CAST_RINT,n);
  Sync();
  DataCopyExtParams p{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
  DataCopyPad(y[offset],output,p); Sync();
 }
 __aicore__ inline void Row(int64_t row){
  int64_t base=row*axis;
  if(axis<=tile){
   uint32_t n=axis; Load(base,n);
   ReduceMax(reduced,value,scratch,n,false); Sync();
   float m=reduced.GetValue(0);
   Adds(value,value,-m,n); Sync(); Exp(value,value,n); Sync();
   ReduceSum(reduced,value,scratch,n); Sync();
   float inverse=1.0f/reduced.GetValue(0);
   Muls(value,value,inverse,n); Sync(); Store(base,n); return;
  }
  float m=-3.402823466e+38F;
  for(int64_t k=0;k<axis;k+=tile){
   uint32_t n=Min(tile,axis-k); Load(base+k,n);
   ReduceMax(reduced,value,scratch,n,false); Sync();
   float v=reduced.GetValue(0); if(v>m)m=v;
  }
  float s=0;
  for(int64_t k=0;k<axis;k+=tile){
   uint32_t n=Min(tile,axis-k); Load(base+k,n);
   Adds(value,value,-m,n); Sync(); Exp(value,value,n); Sync();
   ReduceSum(reduced,value,scratch,n); Sync(); s+=reduced.GetValue(0);
  }
  float inverse=1.0f/s;
  for(int64_t k=0;k<axis;k+=tile){
   uint32_t n=Min(tile,axis-k); Load(base+k,n);
   Adds(value,value,-m,n); Sync(); Exp(value,value,n); Sync();
   Muls(value,value,inverse,n); Sync(); Store(base+k,n);
  }
 }
 __aicore__ inline void Columns(int64_t task){
  int64_t chunks=(inner+tile-1)/tile;
  int64_t start=(task%chunks)*tile;
  int64_t base=(task/chunks)*axis*inner+start;
  uint32_t n=Min(tile,inner-start);
  Duplicate(maximum,-3.402823466e+38F,n); Sync();
  for(int64_t k=0;k<axis;++k){Load(base+k*inner,n); Max(maximum,maximum,value,n); Sync();}
  Duplicate(sum,0.0f,n); Sync();
  for(int64_t k=0;k<axis;++k){
   Load(base+k*inner,n); Sub(value,value,maximum,n); Sync();
   Exp(value,value,n); Sync(); Add(sum,sum,value,n); Sync();
  }
  for(int64_t k=0;k<axis;++k){
   Load(base+k*inner,n); Sub(value,value,maximum,n); Sync();
   Exp(value,value,n); Sync(); Div(value,value,sum,n); Sync(); Store(base+k*inner,n);
  }
 }
 // One strided rectangle in UB: a single input and output transfer per task.
 __aicore__ inline void ColumnsCached(int64_t task){
  int64_t chunks=(inner+tile-1)/tile;
  int64_t start=(task%chunks)*tile;
  int64_t base=(task/chunks)*axis*inner+start;
  uint32_t n=Min(tile,inner-start);
  uint32_t align=32/sizeof(T);
  uint32_t stride=(n+align-1)/align*align;
  uint32_t count=axis*stride;
  DataCopyExtParams p{static_cast<uint16_t>(axis),static_cast<uint32_t>(n*sizeof(T)),static_cast<uint32_t>((inner-n)*sizeof(T)),0,0};
  DataCopyPadExtParams<T> pad{true,0,static_cast<uint8_t>(stride-n),0};
  DataCopyPad(input,x[base],p,pad); Sync();
  if constexpr(sizeof(T)==sizeof(float)) Adds(value,input.template ReinterpretCast<float>(),0.0f,count);
  else Cast(value,input,RoundMode::CAST_NONE,count);
  PipeBarrier<PIPE_V>();
  Adds(scratch,value,0.0f,count); PipeBarrier<PIPE_V>();
  for(int64_t rows=axis;rows>1;){
   int64_t half=rows/2,keep=rows-half;
   Max(scratch,scratch,scratch[keep*stride],half*stride); PipeBarrier<PIPE_V>(); rows=keep;
  }
  BinaryRepeatParams rp{1,1,1,static_cast<uint8_t>(stride/8),static_cast<uint8_t>(stride/8),0};
  for(int64_t k=0;k<axis;k+=255){
   uint8_t repeats=Min(255,axis-k);
   for(uint32_t c=0;c<stride;c+=64){
    uint64_t mask=Min(64,stride-c);
    Sub(value[k*stride+c],value[k*stride+c],scratch[c],mask,repeats,rp);
   }
  }
  PipeBarrier<PIPE_V>(); Exp(value,value,count); PipeBarrier<PIPE_V>();
  Adds(scratch,value,0.0f,count); PipeBarrier<PIPE_V>();
  for(int64_t rows=axis;rows>1;){
   int64_t half=rows/2,keep=rows-half;
   Add(scratch,scratch,scratch[keep*stride],half*stride); PipeBarrier<PIPE_V>(); rows=keep;
  }
  for(int64_t k=0;k<axis;k+=255){
   uint8_t repeats=Min(255,axis-k);
   for(uint32_t c=0;c<stride;c+=64){
    uint64_t mask=Min(64,stride-c);
    Div(value[k*stride+c],value[k*stride+c],scratch[c],mask,repeats,rp);
   }
  }
  PipeBarrier<PIPE_V>();
  if constexpr(sizeof(T)==sizeof(float)) Adds(output.template ReinterpretCast<float>(),value,0.0f,count);
  else Cast(output,value,RoundMode::CAST_RINT,count);
  Sync();
  DataCopyExtParams out{static_cast<uint16_t>(axis),static_cast<uint32_t>(n*sizeof(T)),0,static_cast<uint32_t>((inner-n)*sizeof(T)),0};
  DataCopyPad(y[base],output,out); Sync();
 }
 __aicore__ inline void Pairs(int64_t task){
  int64_t base=task*tile;
  uint32_t n=Min(tile,outer*2-base);
  auto offsets=maximum.ReinterpretCast<uint32_t>();
  Load(base,n); Gather(scratch,value,offsets,(uint32_t)0,n); Sync();
  Max(sum,value,scratch,n); Sync(); Sub(value,value,sum,n); Sync(); Exp(value,value,n); Sync();
  Gather(scratch,value,offsets,(uint32_t)0,n); Sync(); Add(sum,value,scratch,n); Sync();
  Div(value,value,sum,n); Sync(); Store(base,n);
 }
public:
 __aicore__ inline void Init(GM_ADDR px,GM_ADDR py,const SoftmaxTilingData* d){
  outer=d->outer; axis=d->axis; inner=d->inner; tile=d->tile; tasks=d->tasks;
  x.SetGlobalBuffer((__gm__ T*)px); y.SetGlobalBuffer((__gm__ T*)py);
  int64_t capacity=(inner>1 && axis*tile<=8192)?axis*tile:tile;
  pipe.InitBuffer(inputBuf,capacity*sizeof(T)); pipe.InitBuffer(outputBuf,capacity*sizeof(T));
  pipe.InitBuffer(valueBuf,capacity*sizeof(float));
  pipe.InitBuffer(maxBuf,(inner==1 && axis!=2?8:tile)*sizeof(float));
  pipe.InitBuffer(sumBuf,(inner==1 && axis!=2?8:tile)*sizeof(float));
  pipe.InitBuffer(scratchBuf,capacity*sizeof(float)); pipe.InitBuffer(reduceBuf,64);
  input=inputBuf.Get<T>(); output=outputBuf.Get<T>();
  value=valueBuf.Get<float>(); maximum=maxBuf.Get<float>();
  sum=sumBuf.Get<float>(); scratch=scratchBuf.Get<float>(); reduced=reduceBuf.Get<float>();
 }
 __aicore__ inline void Process(){
  if(inner==1 && axis==2){
   auto offsets=maximum.ReinterpretCast<uint32_t>();
   for(uint32_t i=0;i<tile;++i) offsets.SetValue(i,(i^1U)*sizeof(float));
   Sync();
  }
  for(int64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()){
   if(inner==1 && axis==2) Pairs(task);
   else if(inner==1) Row(task);
   else if(axis*tile<=8192) ColumnsCached(task);
   else Columns(task);
  }
 }
};
}
#endif
