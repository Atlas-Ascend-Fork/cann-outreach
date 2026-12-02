#include "leakyrelu.h"
extern "C" __global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);
    NsLeakyrelu::Leakyrelu<DTYPE_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
