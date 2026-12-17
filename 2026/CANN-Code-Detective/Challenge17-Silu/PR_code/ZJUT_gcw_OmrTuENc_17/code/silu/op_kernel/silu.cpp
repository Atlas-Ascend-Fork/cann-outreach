/*!
 * \file silu.cpp
 * \brief Silu 算子 kernel 入口
 *
 * 模板参数为 tiling key（非类型 uint），不是 typename DT_X：
 *   线上脚手架由 tiling_key.h 生成 silu_0_tilingkey / silu_1_tilingkey 两个入口，
 *   框架按 tilingKey 数值实例化，写成 template <typename DT_X> 会报
 *   "invalid explicitly-specified argument for template parameter 'DT_X'"。
 * 约定：0 -> float，1 -> half（与 tiling 侧 ASCENDC_TPL_SEL_PARAM 的 dtype 顺序一致）
 */

#include "silu.h"

template <uint32_t schMode>
__global__ __aicore__ void silu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SiluTilingData);
    GET_TILING_DATA_WITH_STRUCT(SiluTilingData, tilingData, tiling);

    if constexpr (schMode == 0) {
        // float32 实例
        NsSilu::Silu<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == 1) {
        // float16 实例
        NsSilu::Silu<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
