/*!
 * \file gelu_tiling_key.h
 * \brief Tiling 模板参数定义
 */

#ifndef __GELU_TILING_KEY_H__
#define __GELU_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define GELU_TPL_SCH_MODE_0 0
#define GELU_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Gelu,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, GELU_TPL_SCH_MODE_0, GELU_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, GELU_TPL_SCH_MODE_0, GELU_TPL_SCH_MODE_1)));

#include <cstdint>
namespace GeluConfig {
constexpr int64_t DATA_BLOCK_BYTES = 32;
constexpr int64_t BLOCK_ALIGN_ELEMENTS = 512;
constexpr int64_t VECTOR_ALIGN_BYTES = 256;
constexpr int64_t MAX_TILE_ELEMENTS = 8192;
constexpr int64_t QUEUE_BUFFERS = 4;
// Two double-buffered I/O queues plus polynomial scratch; half also needs FP32 x/y.
constexpr uint64_t BufferBytesPerElement(int64_t typeSize)
{
    return QUEUE_BUFFERS * typeSize + (typeSize == 2 ? 3 : 1) * sizeof(float);
}
}
#endif
