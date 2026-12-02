/*!
 * \file add_custom_tiling.h
 * \brief Tiling data definition for the add_custom operator.
 *
 * add_custom: z = x + y (element-wise), float16, 2-D [N2, N1], ND.
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"
#include "tiling/tiling_key.h"
#include <cstdint>

namespace optiling {
using namespace optiling;

/*!
 * \struct AddCustomTilingData
 * \brief Per-core tiling parameters computed by the tiling kernel.
 */
struct AddCustomTilingData : public TilingData {
    uint32_t m_totalCount;     // total element count of x (== y == z)
    uint32_t m_blockCount;     // element count per full block
    uint32_t m_totalBlockNum;  // total number of blocks
};

class AddCustomTilingKey : public TilingKey {
public:
    TILING_KEY_CLASS_HEADER
};

} // namespace optiling

#endif // ADD_CUSTOM_TILING_H
