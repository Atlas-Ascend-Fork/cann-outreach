/*!
 * \file inplace_rsqrt_tiling_key.h
 * \brief InplaceRsqrt tiling key 声明（仅 float16 一种调度模式）
 */
#ifndef INPLACE_RSQRT_TILING_KEY_H
#define INPLACE_RSQRT_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define INPLACE_RSQRT_SCH_MODE_FP16 0U

ASCENDC_TPL_ARGS_DECL(InplaceRsqrt,
                      ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
                                           INPLACE_RSQRT_SCH_MODE_FP16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, INPLACE_RSQRT_SCH_MODE_FP16)));

#endif  // INPLACE_RSQRT_TILING_KEY_H
