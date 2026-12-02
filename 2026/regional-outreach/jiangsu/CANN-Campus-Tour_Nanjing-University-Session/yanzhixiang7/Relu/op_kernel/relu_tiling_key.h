/*!
 * \file relu_tiling_key.h
 * \brief Relu算子tiling key（模板参数）声明
 *
 * Relu算子仅支持float16数据类型，因此只有1个tiling模板模式（schMode = 0）。
 * 未来若扩展更多数据类型（如float32/bfloat16），在此追加对应mode，
 * 并在kernel入口relu.cpp中增加相应的模板分支即可。
 */

#ifndef __RELU_TILING_KEY_H__
#define __RELU_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Relu唯一的tiling模板模式：float16
#define RELU_TPL_SCH_MODE_0 0

ASCENDC_TPL_ARGS_DECL(Relu, ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, RELU_TPL_SCH_MODE_0));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, RELU_TPL_SCH_MODE_0)));

#endif // __RELU_TILING_KEY_H__
