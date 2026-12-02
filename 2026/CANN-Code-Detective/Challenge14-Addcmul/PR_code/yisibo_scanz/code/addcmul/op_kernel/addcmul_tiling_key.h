/*!
 * \file addcmul_tiling_key.h
 * \brief Tiling 模板参数定义
 *
 * schMode 分派（平台模板同款，GET_TPL_TILING_KEY(MODE_n) 即 n）：
 *   0 = fp16 通用路径
 *   1 = fp32 通用路径
 *   （16384=8核x2048 固定直线由 kernel 侧运行时判据
 *     totalNum==16384 && blockFactor==2048 进入，不占 tiling key）
 */

#ifndef __ADDCMUL_TILING_KEY_H__
#define __ADDCMUL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define ADDCMUL_TPL_SCH_MODE_0 0
#define ADDCMUL_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Addcmul,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ADDCMUL_TPL_SCH_MODE_0, ADDCMUL_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ADDCMUL_TPL_SCH_MODE_0, ADDCMUL_TPL_SCH_MODE_1)));

#endif
