#ifndef ATANH_TILING_H
#define ATANH_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AtanhTilingData)
    TILING_DATA_FIELD(uint32_t, totalLen);       // 总数据量，即 N4*N3*N2*N1
    TILING_DATA_FIELD(uint32_t, tileDataNum);    // 单次流水处理的数据量
    TILING_DATA_FIELD(uint32_t, perCoreDataLen); // 单核处理的数据量（tileDataNum 的整数倍）
END_TILING_DATA_DEF

} // namespace optiling

#endif // ATANH_TILING_H
