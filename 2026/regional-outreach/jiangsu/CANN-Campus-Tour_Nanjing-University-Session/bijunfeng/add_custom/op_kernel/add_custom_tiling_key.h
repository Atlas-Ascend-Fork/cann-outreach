#ifndef ADD_CUSTOM_TILING_KEY_H
#define ADD_CUSTOM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// 本算子仅实例化 float16 一条模板路径，与 op_host 中的 DT_FLOAT16 一一对应。
ASCENDC_TPL_ARGS_DECL(
    AddCustom,
    ASCENDC_TPL_DATATYPE_DECL(DT_X, C_DT_FLOAT16),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DT_X, C_DT_FLOAT16),
    ),
);

#endif  // ADD_CUSTOM_TILING_KEY_H
