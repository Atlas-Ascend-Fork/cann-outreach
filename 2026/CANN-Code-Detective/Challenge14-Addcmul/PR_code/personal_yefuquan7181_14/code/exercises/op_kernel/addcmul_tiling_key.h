/*!
 * \file addcmul_tiling_key.h
 * \brief Tiling template parameter definition (schMode based).
 *
 * schMode selects the element type instantiation:
 *   0 -> half (float16)
 *   1 -> float (float32)
 */

#ifndef __ADDCMUL_TILING_KEY_H__
#define __ADDCMUL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define ADDCMUL_TPL_SCH_MODE_0 0  // half
#define ADDCMUL_TPL_SCH_MODE_1 1  // float

ASCENDC_TPL_ARGS_DECL(
    Addcmul,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
                          ADDCMUL_TPL_SCH_MODE_0, ADDCMUL_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         ADDCMUL_TPL_SCH_MODE_0, ADDCMUL_TPL_SCH_MODE_1)));

#endif
