/*!
 * \file inplace_rsqrt.cpp
 * \brief InplaceRsqrt kernel 入口
 *
 * 原位算子只有 1 个张量参数 self（读写同一块 GM），计算完成后 self 的内容即为结果。
 */
#include "inplace_rsqrt.h"
#include "inplace_rsqrt_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(InplaceRsqrtTilingData);
    GET_TILING_DATA_WITH_STRUCT(InplaceRsqrtTilingData, tilingData, tiling);

    if constexpr (schMode == INPLACE_RSQRT_SCH_MODE_FP16) {
        NsInplaceRsqrt::InplaceRsqrt<half> op;
        op.Init(self, &tilingData);
        op.Process();
    }
}
