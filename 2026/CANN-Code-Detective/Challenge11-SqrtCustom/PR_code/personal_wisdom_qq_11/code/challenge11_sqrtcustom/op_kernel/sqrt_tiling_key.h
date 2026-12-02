/*!
 * \file sqrt_tiling_key.h
 * \brief Sqrt 模板参数声明（wisdom_qq 独立实现）
 *
 * 以输入 dtype 作为唯一模板维度：float / float16 各编译一个 kernel 实例，
 * host 侧用 ASCENDC_TPL_SEL_PARAM 按 dtype 自动生成并设置 tilingKey。
 */

#ifndef __SQRT_TILING_KEY_H__
#define __SQRT_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Sqrt,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT, C_DT_FLOAT16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT, C_DT_FLOAT16)));

#endif
