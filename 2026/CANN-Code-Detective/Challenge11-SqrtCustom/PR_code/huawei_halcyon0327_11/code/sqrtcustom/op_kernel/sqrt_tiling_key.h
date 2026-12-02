#ifndef SQRT_TILING_KEY_H
#define SQRT_TILING_KEY_H
#include "ascendc/host_api/tiling/template_argument.h"

// 0/1 are fixed-size FP16/FP32. 2/3 use runtime dimensions.
ASCENDC_TPL_ARGS_DECL(Sqrt, ASCENDC_TPL_UINT_DECL(mode, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3)));
#endif

