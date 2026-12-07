#include "logaddexp.h"

template <uint32_t schMode>
__global__ __aicore__ void logaddexp(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogaddexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogaddexpTilingData, tilingData, tiling);
    NsLogaddexp::Logaddexp<float> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
