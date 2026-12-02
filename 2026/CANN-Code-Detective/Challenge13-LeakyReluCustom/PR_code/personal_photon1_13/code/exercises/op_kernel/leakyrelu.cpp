#include "leakyrelu.h"
template <typename DT_X>
__global__ __aicore__ void leakyrelu(GM_ADDR x,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
 REGISTER_TILING_DEFAULT(LeakyreluTilingData);
 GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData,data,tiling);
 NsLeakyrelu::Leakyrelu<DT_X> op; op.Init(x,y,&data); op.Process();
}
