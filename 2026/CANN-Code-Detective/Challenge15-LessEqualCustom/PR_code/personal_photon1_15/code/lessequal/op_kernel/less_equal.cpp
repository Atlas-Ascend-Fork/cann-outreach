#include "less_equal.h"
template <typename DT_X>
__global__ __aicore__ void less_equal(GM_ADDR x1,GM_ADDR x2,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
 REGISTER_TILING_DEFAULT(LessEqualTilingData);
 GET_TILING_DATA_WITH_STRUCT(LessEqualTilingData,data,tiling);
 NsLessEqual::LessEqual<DT_X> op; op.Init(x1,x2,y,&data); op.Process();
}
