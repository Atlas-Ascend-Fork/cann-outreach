#include "leakyrelu.h"
template <uint32_t DT_X>
__global__ __aicore__ void leakyrelu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyreluTilingData);
        GET_TILING_DATA_WITH_STRUCT(LeakyreluTilingData, tilingData, tiling);
            if constexpr (DT_X == 0) {
                    NsLeakyrelu::Leakyrelu<float> op;
                            op.Init(x, y, &tilingData);
                                    op.Process();
                                        } else {
                                                NsLeakyrelu::Leakyrelu<half> op;
                                                        op.Init(x, y, &tilingData);
                                                                op.Process();
                                                                    }
                                                                    }
                                                                    