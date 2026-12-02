/*!
 * \file sqrt_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * mode0 = fp16（half）、mode1 = fp32（float）：与平台模板期望一致
 * （(8,2048) DT_FLOAT 期望 tiling key = 1）。
 */

#ifndef __SQRT_TILING_KEY_H__
#define __SQRT_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SQRT_CUSTOM_TPL_SCH_MODE_0 0
#define SQRT_CUSTOM_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Sqrt, // 与算子注册名（OP_ADD(Sqrt)）保持一致；该参数仅作声明标识，不参与 TilingKey 编码
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, SQRT_CUSTOM_TPL_SCH_MODE_0, SQRT_CUSTOM_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, SQRT_CUSTOM_TPL_SCH_MODE_0, SQRT_CUSTOM_TPL_SCH_MODE_1)));

#endif // __SQRT_TILING_KEY_H__
