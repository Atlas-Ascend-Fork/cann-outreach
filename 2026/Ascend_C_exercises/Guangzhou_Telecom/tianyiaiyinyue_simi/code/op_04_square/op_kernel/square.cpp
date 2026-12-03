/*!
 * \file square.cpp
 * \brief Square 算子 kernel 入口
 */

#include "square.h"

enum class SquareTilingKey : uint32_t
{
    TILING_KEY_SQUARE_MODE_0 = 0,
    TILING_KEY_SQUARE_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void square(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 纯 Vector 算子：只启动 AIV，避免默认 MIX 派发空转的 Cube 核
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SquareTilingData);
    GET_TILING_DATA_WITH_STRUCT(SquareTilingData, tilingData, tiling);
    // TPipe 放在 Kernel 对象外部，避免抑制类内标量的常量折叠
    AscendC::TPipe pipe;
    if constexpr (schMode == static_cast<uint32_t>(SquareTilingKey::TILING_KEY_SQUARE_MODE_0)) {
        NsSquare::Square<half> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(SquareTilingKey::TILING_KEY_SQUARE_MODE_1)) {
        NsSquare::Square<float> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
}
