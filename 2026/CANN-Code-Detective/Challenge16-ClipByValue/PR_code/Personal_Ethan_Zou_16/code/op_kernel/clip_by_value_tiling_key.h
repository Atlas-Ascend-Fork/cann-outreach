/*!
 * \file clip_by_value_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __CLIPBYVALUE_TILING_KEY_H__
#define __CLIPBYVALUE_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define CLIPBYVALUE_TPL_SCH_MODE_0 0
#define CLIPBYVALUE_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    ClipByValue,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, CLIPBYVALUE_TPL_SCH_MODE_0, CLIPBYVALUE_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, CLIPBYVALUE_TPL_SCH_MODE_0, CLIPBYVALUE_TPL_SCH_MODE_1)));

#include <cstdint>
namespace ClipByValueConfig {
constexpr int64_t DATA_BLOCK_BYTES = 32;
constexpr int64_t BLOCK_ALIGN_ELEMENTS = 512;
constexpr int64_t VECTOR_ALIGN_BYTES = 256;
constexpr int64_t MAX_TILE_ELEMENTS = 8192;
constexpr int64_t QUEUE_BUFFERS = 8;
}
#endif
