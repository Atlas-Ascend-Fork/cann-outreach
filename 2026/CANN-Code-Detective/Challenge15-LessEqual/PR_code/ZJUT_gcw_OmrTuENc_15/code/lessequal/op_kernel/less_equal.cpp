/*!
 * \file less_equal.cpp
 * \brief LessEqual 算子 kernel 入口
 */

#include "less_equal.h"

// 线上 tiling_key.h 采用 ASCENDC_TPL_UINT_DECL(schMode, ...)，
// 框架按 tilingKey 生成 less_equal<0> / less_equal<1> 两个实例，
// 因此这里必须是 uint32_t 非类型模板参数，不能用 typename DT_X。
enum class LessEqualTilingKey : uint32_t
{
    TILING_KEY_LESS_EQUAL_MODE_0 = 0,  // float16
    TILING_KEY_LESS_EQUAL_MODE_1 = 1,  // float32
};

template <uint32_t schMode>
__global__ __aicore__ void less_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LessEqualTilingData);
    GET_TILING_DATA_WITH_STRUCT(LessEqualTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESS_EQUAL_MODE_0)) {
        NsLessEqual::LessEqual<half> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LessEqualTilingKey::TILING_KEY_LESS_EQUAL_MODE_1)) {
        NsLessEqual::LessEqual<float> op;
        op.Init(x1, x2, y, &tilingData);
        op.Process();
    }
}
