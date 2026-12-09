/*!
 * \file softmax_tiling_key.h
 * \brief Kernel instantiations for the three input/output storage types.
 */
#ifndef SOFTMAX_TILING_KEY_H
#define SOFTMAX_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_FP16 0
#define SOFTMAX_FP32 1
#define SOFTMAX_BF16 2

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, SOFTMAX_FP16, SOFTMAX_FP32, SOFTMAX_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, SOFTMAX_FP16, SOFTMAX_FP32, SOFTMAX_BF16)));

#endif
