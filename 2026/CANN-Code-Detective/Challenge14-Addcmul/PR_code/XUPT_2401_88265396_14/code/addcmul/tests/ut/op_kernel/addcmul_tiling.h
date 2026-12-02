/*!
 * \file addcmul_tiling.h
 * \brief Addcmul tiling 数据定义
 */

#ifndef _I_ADDCMUL_TILING_H_
#define _I_ADDCMUL_TILING_H_

#include <cstdint>
#include "../../../op_kernel/addcmul_tiling_data.h"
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

// The CPU test constructs a tilingStruct in its GM allocation before launch.
#undef GET_TILING_DATA_WITH_STRUCT
#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    if ((tilingArg) == nullptr) {                                      \
        return;                                                        \
    }                                                                  \
    const auto& tilingData = *reinterpret_cast<const tilingStruct*>(tilingArg)

#endif
