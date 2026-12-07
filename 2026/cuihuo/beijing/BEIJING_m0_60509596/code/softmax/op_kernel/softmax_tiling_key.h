/*!
 * \file softmax_tiling_key.h
 * \brief Explicit FP16, FP32 and BF16 kernel dispatch.
 */
#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_TPL_SCH_MODE_0 0 // FP16
#define SOFTMAX_TPL_SCH_MODE_1 1 // FP32
#define SOFTMAX_TPL_SCH_MODE_2 2 // BF16: not interchangeable with FP16.

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(
        schMode, 2, ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1, SOFTMAX_TPL_SCH_MODE_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode, ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1, SOFTMAX_TPL_SCH_MODE_2)));

#endif
