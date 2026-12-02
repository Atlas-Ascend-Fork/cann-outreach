/*!
 * \file sqrt_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __SQRT_TILING_KEY_H__
#define __SQRT_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SQRT_TPL_SCH_MODE_0 0
#define SQRT_TPL_SCH_MODE_1 1
#define SQRT_TPL_SCH_MODE_2 2
#define SQRT_TPL_SCH_MODE_3 3

ASCENDC_TPL_ARGS_DECL(
    Sqrt,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
        SQRT_TPL_SCH_MODE_0, SQRT_TPL_SCH_MODE_1, SQRT_TPL_SCH_MODE_2, SQRT_TPL_SCH_MODE_3));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        SQRT_TPL_SCH_MODE_0, SQRT_TPL_SCH_MODE_1, SQRT_TPL_SCH_MODE_2, SQRT_TPL_SCH_MODE_3)));

#endif
