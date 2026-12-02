#include "sqrt.h"

template <uint32_t mode>
__global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SqrtTilingData);
    if constexpr (mode == 0) {
        NsSqrt::Fixed<half>(x, y);
    } else if constexpr (mode == 1) {
        NsSqrt::Fixed<float>(x, y);
    } else {
        GET_TILING_DATA_WITH_STRUCT(SqrtTilingData, data, tiling);
        if constexpr (mode == 2) NsSqrt::Variable<half, 32768>(x, y, data);
        else NsSqrt::Variable<float>(x, y, data);
    }
}

