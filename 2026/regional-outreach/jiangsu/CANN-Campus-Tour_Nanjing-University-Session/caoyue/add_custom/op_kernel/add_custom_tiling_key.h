/*!
 * \file add_custom_tiling_key.h
 * \brief add_custom 算子 Tiling 模板参数定义（本算子仅支持 float16）
 *
 * host 侧 tiling 通过 ASCENDC_TPL_SEL_PARAM 选择实例，
 * kernel 侧入口以模板参数 DT_X 接收对应类型。
 */

#ifndef __ADD_CUSTOM_TILING_KEY_H__
#define __ADD_CUSTOM_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(AddCustom,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT16),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT16),
    ),
);

#endif // __ADD_CUSTOM_TILING_KEY_H__