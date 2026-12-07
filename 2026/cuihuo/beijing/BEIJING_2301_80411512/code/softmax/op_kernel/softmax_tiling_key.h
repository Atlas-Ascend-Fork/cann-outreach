/*!
 * \file softmax_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * schMode 与输入 dtype 一一对应，host 与 kernel 共用该枚举：
 *   0 -> float16；1 -> float32；2 -> bfloat16
 * 位宽为 2，保证 3 个取值都能被编码（GET_TPL_TILING_KEY 按取值在列表中的下标编码）。
 */

#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_TPL_SCH_MODE_0 0
#define SOFTMAX_TPL_SCH_MODE_1 1
#define SOFTMAX_TPL_SCH_MODE_2 2

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1,
                          SOFTMAX_TPL_SCH_MODE_2));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, SOFTMAX_TPL_SCH_MODE_0, SOFTMAX_TPL_SCH_MODE_1,
                         SOFTMAX_TPL_SCH_MODE_2)));

#endif
