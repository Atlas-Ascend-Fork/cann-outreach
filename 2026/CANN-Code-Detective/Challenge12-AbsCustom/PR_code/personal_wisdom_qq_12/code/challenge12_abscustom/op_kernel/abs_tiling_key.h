/*!
 * \file abs_tiling_key.h
 * \brief Abs 模板参数声明（wisdom_qq 独立实现）
 *
 * 模板维度 = 输入 dtype；host 侧 ASCENDC_TPL_SEL_PARAM 按 dtype 编码 tilingKey。
 */

#ifndef __ABS_TILING_KEY_H__
#define __ABS_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Abs,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT, C_DT_FLOAT16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT, C_DT_FLOAT16)));

#endif
