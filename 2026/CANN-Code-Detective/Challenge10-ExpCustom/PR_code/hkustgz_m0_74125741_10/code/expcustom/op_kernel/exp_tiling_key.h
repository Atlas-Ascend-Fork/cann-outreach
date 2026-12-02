#ifndef __EXP_TILING_KEY_H__
#define __EXP_TILING_KEY_H__
#include "ascendc/host_api/tiling/template_argument.h"
#define EXP_TPL_SCH_MODE_0 0
#define EXP_TPL_SCH_MODE_1 1
ASCENDC_TPL_ARGS_DECL(Exp, ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, 0, 1, 2, 3)));
#endif
