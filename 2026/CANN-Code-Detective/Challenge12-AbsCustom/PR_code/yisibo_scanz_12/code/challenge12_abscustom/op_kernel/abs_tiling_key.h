/*!
 * \file abs_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __ABS_TILING_KEY_H__
#define __ABS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// schMode 模板实例编号：0 -> float16 实例，1 -> float32 实例
#define ABS_TPL_SCH_MODE_HALF 0
#define ABS_TPL_SCH_MODE_FLOAT 1

// AIV_ONLY：纯向量算子只拉起 Vector 核，避免 Cube 核空转产生的启动/初始化头开销。
// KERNEL_TYPE_SEL 不参与 TilingKey 编码，tilingKey 仍由 schMode 决定（half->0 / float->1）。
ASCENDC_TPL_ARGS_DECL(
    Abs,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ABS_TPL_SCH_MODE_HALF, ABS_TPL_SCH_MODE_FLOAT));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ABS_TPL_SCH_MODE_HALF, ABS_TPL_SCH_MODE_FLOAT)));

#endif
