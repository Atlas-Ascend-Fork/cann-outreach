/*!
 * \file add_custom_tiling_key.h
 * \brief add_custom 算子 Tiling 模板参数定义（本算子仅支持 float16）
 *
 * 模板参数 DT_X 只实例化 C_DT_FLOAT16，与 op_host 侧原型声明的
 * 数据类型（ge::DT_FLOAT16）一一对应。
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
