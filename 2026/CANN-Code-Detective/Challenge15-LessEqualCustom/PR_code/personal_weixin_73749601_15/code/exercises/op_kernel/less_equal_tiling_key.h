/*!
 * \file less_equal_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __LESS_EQUAL_TILING_KEY_H__
#define __LESS_EQUAL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    LessEqual,
    ASCENDC_TPL_DATATYPE_DECL(DT_X1, C_DT_FLOAT16, C_DT_FLOAT));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_X1, C_DT_FLOAT16, C_DT_FLOAT)));

#endif
