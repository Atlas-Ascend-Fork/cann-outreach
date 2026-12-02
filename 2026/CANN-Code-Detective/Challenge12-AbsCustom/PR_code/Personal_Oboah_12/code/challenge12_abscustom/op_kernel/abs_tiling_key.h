/*!
 * \file abs_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __ABS_TILING_KEY_H__
#define __ABS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 计算实例编号：0 -> float16 实例，1 -> float32 实例（与 tilingKey 一一对应）
#define ABS_TPL_MODE_FP16 0
#define ABS_TPL_MODE_FP32 1

ASCENDC_TPL_ARGS_DECL(
    Abs,
    ASCENDC_TPL_UINT_DECL(calcMode, 1, ASCENDC_TPL_UI_LIST, ABS_TPL_MODE_FP16, ABS_TPL_MODE_FP32));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(calcMode, ASCENDC_TPL_UI_LIST, ABS_TPL_MODE_FP16, ABS_TPL_MODE_FP32)));

#endif
