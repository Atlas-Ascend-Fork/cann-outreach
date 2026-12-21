#include "add_custom.h"
#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(AddCustomTiling)
    TILING_DATA_FIELD_DEF(uint64_t, totalElementNum);
    TILING_DATA_FIELD_DEF(uint32_t, repeatTimes);
    TILING_DATA_FIELD_DEF(uint32_t, calcLength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTiling)

namespace AddCustomKernel {

using namespace AscendC;

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    const uint32_t elementNum = static_cast<uint32_t>(tilingData.totalElementNum);

    constexpr uint32_t calcLength = 32 * 1024 / sizeof(half);
    uint32_t repeatTimes = (elementNum + calcLength - 1) / calcLength;

    AddCustom<half> op;
    op.Init(x, y, z, elementNum, repeatTimes, calcLength);
    op.Process();
}

} // namespace AddCustomKernel