/*!
 * \file atanh_tiling_key.h
 * \brief atanh 算子 Tiling 模板参数定义（本算子仅支持 float16）
 */

#ifndef __ATANH_TILING_KEY_H__
#define __ATANH_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(Atanh,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT16),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT16),
    ),
);

#endif // __ATANH_TILING_KEY_H__
