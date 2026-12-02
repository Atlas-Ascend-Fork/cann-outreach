/*!
 * \file leakyrelu_tiling_key.h
 * \brief 按输入 dtype 选择 kernel 模板实例（float / half）
 */
#ifndef __LEAKYRELU_TILING_KEY_H__
#define __LEAKYRELU_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Leakyrelu,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT, C_DT_FLOAT16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT, C_DT_FLOAT16)));

#endif
