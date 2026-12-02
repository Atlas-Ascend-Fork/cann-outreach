/*!
 * \file sqrt.cpp
 * \brief Sqrt 算子 kernel 入口
 */

#include "sqrt.h"

enum class SqrtTilingKey : uint32_t
{
    TILING_KEY_SQRT_MODE_0 = 0,
    TILING_KEY_SQRT_MODE_1 = 1,
    TILING_KEY_SQRT_FIXED_HALF = 2,
    TILING_KEY_SQRT_FIXED_FLOAT = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(SqrtTilingData);
    if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_FIXED_HALF)) {
        NsSqrt::RunFixedTile<half>(x, y);
    } else if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_FIXED_FLOAT)) {
        NsSqrt::RunFixedTile<float>(x, y);
    } else {
        GET_TILING_DATA_WITH_STRUCT(SqrtTilingData, tilingData, tiling);
        if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_MODE_0)) {
            NsSqrt::RunSqrt<half>(x, y, &tilingData);
        }
        if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_MODE_1)) {
            NsSqrt::RunSqrt<float>(x, y, &tilingData);
        }
    }
    if constexpr (schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_FIXED_HALF) ||
        schMode == static_cast<uint32_t>(SqrtTilingKey::TILING_KEY_SQRT_FIXED_FLOAT)) {
        // 固定路径内部已建立 MTE2 -> V -> MTE3 的顺序，这里等待最后一次 GM 写完再退出。
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    } else {
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}
