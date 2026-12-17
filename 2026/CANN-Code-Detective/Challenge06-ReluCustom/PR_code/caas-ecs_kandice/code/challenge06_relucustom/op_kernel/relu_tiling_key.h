/*!
 * \file relu_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * schMode 编码：0 = float32 实例，1 = float16 实例。
 * op_host 侧按输入 dtype SetTilingKey，kernel 侧按同值选择实例。
 */

#ifndef __RELU_TILING_KEY_H__
#define __RELU_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(
    Relu,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, 0, 1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 0, 1)));

#endif
