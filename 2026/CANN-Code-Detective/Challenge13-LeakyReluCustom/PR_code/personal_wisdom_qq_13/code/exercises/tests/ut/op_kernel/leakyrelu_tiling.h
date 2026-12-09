/*!
 * \file leakyrelu_tiling.h
 * \brief kernel 侧 UT 的 tiling 装载辅助（wisdom_qq 独立实现）
 */

#ifndef _I_LEAKYRELU_TILING_WQ_H_
#define _I_LEAKYRELU_TILING_WQ_H_

#include <cstdint>
#include <cstring>
#include "../../../op_kernel/leakyrelu_tiling_data.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "graph/c_types.h"
#include "ascendc/host_api/tiling/template_argument.h"

#ifndef __aicore__
#define __aicore__
#endif

#ifndef __gm__
#define __gm__
#endif

#ifndef __ubuf__
#define __ubuf__
#endif

inline void LoadSimTiling(uint8_t* raw, LeakyreluTilingData* out)
{
    memcpy(out, raw, sizeof(LeakyreluTilingData));
}

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                              \
    LoadSimTiling(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    LeakyreluTilingData tilingData;            \
    LoadSimTiling(tilingArg, &tilingData)

#endif
