#include "softmax.h"
template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
 REGISTER_TILING_DEFAULT(SoftmaxTilingData);
 GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, t, tiling);
 if constexpr (schMode==0) { NsSoftmax::Softmax<half> op; op.Init(x,y,&t); op.Process(); }
 if constexpr (schMode==1) { NsSoftmax::Softmax<float> op; op.Init(x,y,&t); op.Process(); }
 if constexpr (schMode==2) { NsSoftmax::Softmax<bfloat16_t> op; op.Init(x,y,&t); op.Process(); }
}
