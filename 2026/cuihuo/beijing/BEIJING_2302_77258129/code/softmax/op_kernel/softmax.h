#ifndef SOFTMAX_H
#define SOFTMAX_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"
namespace NsSoftmax {
using namespace AscendC;
template<class T> class Softmax {
 static constexpr uint32_t K=4096;
 TPipe pipe;
 TQue<QuePosition::VECIN,1> iq;
 TQue<QuePosition::VECOUT,1> oq;
 TBuf<QuePosition::VECCALC> fb,mb,sb,tmpb,rb;
 GlobalTensor<T> x,y;
 int64_t outer,axis,inner;
 __aicore__ inline float NegInf(){union{uint32_t u;float f;}v;v.u=0xff800000;return v.f;}
 __aicore__ inline void Load(int64_t off,uint32_t n,LocalTensor<float> f){
  auto a=iq.AllocTensor<T>();
  DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
  DataCopyPadExtParams<T> pad{false,0,0,0};
  DataCopyPad(a,x[off],cp,pad);iq.EnQue(a);a=iq.DeQue<T>();
  if constexpr(sizeof(T)==4)Adds(f,a,0.0f,n);else Cast(f,a,RoundMode::CAST_NONE,n);
  PipeBarrier<PIPE_V>();iq.FreeTensor(a);
 }
 __aicore__ inline void Store(int64_t off,uint32_t n,LocalTensor<float> f){
  auto a=oq.AllocTensor<T>();
  if constexpr(sizeof(T)==4)Adds(a,f,0.0f,n);else Cast(a,f,RoundMode::CAST_RINT,n);
  oq.EnQue(a);a=oq.DeQue<T>();
  DataCopyExtParams cp{1,static_cast<uint32_t>(n*sizeof(T)),0,0,0};
  DataCopyPad(y[off],a,cp);oq.FreeTensor(a);
 }
 __aicore__ inline float Scalar(LocalTensor<float> t){
  SetFlag<HardEvent::V_S>(0);WaitFlag<HardEvent::V_S>(0);return t.GetValue(0);
 }
 __aicore__ inline void LastAxis(int64_t row){
  auto f=fb.Get<float>(),tmp=tmpb.Get<float>(),r=rb.Get<float>();
  float maxv=NegInf(),sum=0.0f;
  if(axis<=K){
   uint32_t n=static_cast<uint32_t>(axis);Load(row*axis,n,f);
   ReduceMax(r,f,tmp,n,false);maxv=Scalar(r);
   Adds(f,f,-maxv,n);PipeBarrier<PIPE_V>();Exp(f,f,n);PipeBarrier<PIPE_V>();
   ReduceSum(r,f,tmp,n);sum=Scalar(r);
   Muls(f,f,1.0f/sum,n);PipeBarrier<PIPE_V>();Store(row*axis,n,f);return;
  }
  for(int64_t j=0;j<axis;j+=K){
   uint32_t n=static_cast<uint32_t>(axis-j<K?axis-j:K);
   Load(row*axis+j,n,f);ReduceMax(r,f,tmp,n,false);float v=Scalar(r);if(v>maxv)maxv=v;
  }
  for(int64_t j=0;j<axis;j+=K){
   uint32_t n=static_cast<uint32_t>(axis-j<K?axis-j:K);
   Load(row*axis+j,n,f);Adds(f,f,-maxv,n);PipeBarrier<PIPE_V>();
   Exp(f,f,n);PipeBarrier<PIPE_V>();ReduceSum(r,f,tmp,n);sum+=Scalar(r);
  }
  for(int64_t j=0;j<axis;j+=K){
   uint32_t n=static_cast<uint32_t>(axis-j<K?axis-j:K);
   Load(row*axis+j,n,f);Adds(f,f,-maxv,n);PipeBarrier<PIPE_V>();
   Exp(f,f,n);PipeBarrier<PIPE_V>();Muls(f,f,1.0f/sum,n);PipeBarrier<PIPE_V>();Store(row*axis+j,n,f);
  }
 }
 __aicore__ inline void InnerAxis(int64_t o,int64_t col,uint32_t n){
  auto f=fb.Get<float>(),m=mb.Get<float>(),s=sb.Get<float>();
  Duplicate(m,NegInf(),n);Duplicate(s,0.0f,n);PipeBarrier<PIPE_V>();
  for(int64_t j=0;j<axis;++j){Load((o*axis+j)*inner+col,n,f);Max(m,m,f,n);PipeBarrier<PIPE_V>();}
  for(int64_t j=0;j<axis;++j){
   Load((o*axis+j)*inner+col,n,f);Sub(f,f,m,n);PipeBarrier<PIPE_V>();
   Exp(f,f,n);PipeBarrier<PIPE_V>();Add(s,s,f,n);PipeBarrier<PIPE_V>();
  }
  for(int64_t j=0;j<axis;++j){
   Load((o*axis+j)*inner+col,n,f);Sub(f,f,m,n);PipeBarrier<PIPE_V>();
   Exp(f,f,n);PipeBarrier<PIPE_V>();Div(f,f,s,n);PipeBarrier<PIPE_V>();Store((o*axis+j)*inner+col,n,f);
  }
 }
public:
 __aicore__ inline void Init(GM_ADDR in,GM_ADDR out,const SoftmaxTilingData* t){
  outer=t->outer;axis=t->axis;inner=t->inner;
  x.SetGlobalBuffer((__gm__ T*)in,t->totalNum);y.SetGlobalBuffer((__gm__ T*)out,t->totalNum);
  pipe.InitBuffer(iq,1,K*sizeof(T));pipe.InitBuffer(oq,1,K*sizeof(T));
  pipe.InitBuffer(fb,K*4);pipe.InitBuffer(mb,K*4);pipe.InitBuffer(sb,K*4);
  pipe.InitBuffer(tmpb,K*4);pipe.InitBuffer(rb,32);
 }
 __aicore__ inline void Process(){
  int64_t tiles=(inner+K-1)/K,tasks=outer*tiles;
  for(int64_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()){
   if(inner==1)LastAxis(task);
   else{int64_t o=task/tiles,col=(task%tiles)*K;uint32_t n=static_cast<uint32_t>(inner-col<K?inner-col:K);InnerAxis(o,col,n);}
  }
 }
};
}
#endif
