/*!
 * \file abs.cpp
 * \brief Abs 算子 kernel 入口
 */

#include "abs.h"

// 注意：评测编译框架会以 abs<字面量> 的形式调用本入口（模板参数为非类型值），
// 因此入口必须使用非类型模板参数，再在函数体内按 schMode 分发到具体 dtype。
template <uint32_t schMode>
__global__ __aicore__ void abs(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AbsTilingData);
    GET_TILING_DATA_WITH_STRUCT(AbsTilingData, tilingData, tiling);
    if constexpr (schMode == ABS_TPL_SCH_MODE_0) {
        // schMode = 0：输入为 float（host 侧按 ge::DT_FLOAT=0 生成 tilingKey 0）
        NsAbs::AbsImpl<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == ABS_TPL_SCH_MODE_1) {
        // schMode = 1：输入为 half（host 侧按 ge::DT_FLOAT16=1 生成 tilingKey 1）
        NsAbs::AbsImpl<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}