#include "kernel_operator.h"
using namespace AscendC;
// Correctness-first, one core; vectorize aligned blocks, scalar-copy only the tail.
class KernelAddCustom {
public:
  __aicore__ inline void Init(GM_ADDR x,GM_ADDR y,GM_ADDR z,uint32_t n) {
    n_=n; x_.SetGlobalBuffer((__gm__ half*)x,n);
    y_.SetGlobalBuffer((__gm__ half*)y,n); z_.SetGlobalBuffer((__gm__ half*)z,n);
    pipe_.InitBuffer(qx_,1,TILE*sizeof(half));
    pipe_.InitBuffer(qy_,1,TILE*sizeof(half));
    pipe_.InitBuffer(qz_,1,TILE*sizeof(half));
  }
  __aicore__ inline void Run() {
    for(uint32_t pos=0;pos<n_;) {
      uint32_t count=n_-pos; if(count>TILE) count=TILE;
      auto a=qx_.AllocTensor<half>(); auto b=qy_.AllocTensor<half>();
      if(count%16==0) { DataCopy(a,x_[pos],count); DataCopy(b,y_[pos],count); }
      else { for(uint32_t i=0;i<count;++i) { a.SetValue(i,x_.GetValue(pos+i)); b.SetValue(i,y_.GetValue(pos+i)); } }
      PipeBarrier<PIPE_ALL>();
      qx_.EnQue(a); qy_.EnQue(b);
      a=qx_.DeQue<half>(); b=qy_.DeQue<half>();
      auto c=qz_.AllocTensor<half>(); Add(c,a,b,count);
      qz_.EnQue(c); qx_.FreeTensor(a); qy_.FreeTensor(b);
      c=qz_.DeQue<half>();
      if(count%16==0) DataCopy(z_[pos],c,count);
      else { PipeBarrier<PIPE_ALL>(); for(uint32_t i=0;i<count;++i) z_.SetValue(pos+i,c.GetValue(i)); }
      qz_.FreeTensor(c); pos+=count;
    }
  }
private:
  static constexpr uint32_t TILE=1024;
  uint32_t n_; TPipe pipe_;
  TQue<QuePosition::VECIN,1> qx_,qy_;
  TQue<QuePosition::VECOUT,1> qz_;
  GlobalTensor<half> x_,y_,z_;
};
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x,GM_ADDR y,GM_ADDR z,GM_ADDR workspace,GM_ADDR tiling) {
  GET_TILING_DATA(data,tiling);
  KernelAddCustom op; op.Init(x,y,z,data.totalLength); op.Run();
}
