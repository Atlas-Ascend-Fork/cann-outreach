#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace AscendC {
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD(uint32_t, totalLength);
    TILING_DATA_FIELD(uint32_t, tileNum);
    TILING_DATA_FIELD(uint32_t, alignedLength);
END_TILING_DATA_DEF

REGISTER_TILING_DATA(AddCustomTilingData, AddCustomTilingData);
}
#endif // ADD_CUSTOM_TILING_H
