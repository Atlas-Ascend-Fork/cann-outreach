/*!
 * \file softmax_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * schMode 0: float16 (half)   1: float32 (float)   2: bfloat16 (bfloat16_t)
 */

#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_TPL_SCH_MODE_0 0
#define SOFTMAX_TPL_SCH_MODE_1 1
#define SOFTMAX_TPL_SCH_MODE_2 2

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1,
                          SOFTMAX_TPL_SCH_MODE_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1,
                         SOFTMAX_TPL_SCH_MODE_2)));

#endif
