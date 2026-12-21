#ifndef ADD_CUSTOM_TILING_H_
#define ADD_CUSTOM_TILING_H_

#include "register/register.h"

namespace AscendC {

struct AddCustomTilingData {
    uint64_t totalElementNum;
    uint32_t repeatTimes;
    uint32_t calcLength;
};

} // namespace AscendC

#endif // ADD_CUSTOM_TILING_H_