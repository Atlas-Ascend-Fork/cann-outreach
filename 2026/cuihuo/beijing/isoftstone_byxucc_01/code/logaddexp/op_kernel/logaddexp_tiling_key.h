/*!
 * \file logaddexp_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __LOGADDEXP_TILING_KEY_H__
#define __LOGADDEXP_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define LOGADDEXP_TPL_SCH_MODE_0 0
#define LOGADDEXP_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Logaddexp,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, LOGADDEXP_TPL_SCH_MODE_0, LOGADDEXP_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, LOGADDEXP_TPL_SCH_MODE_0, LOGADDEXP_TPL_SCH_MODE_1)));

#endif
