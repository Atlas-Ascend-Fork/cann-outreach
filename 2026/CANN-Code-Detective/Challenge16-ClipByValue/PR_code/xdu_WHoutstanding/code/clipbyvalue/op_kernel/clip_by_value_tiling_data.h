/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIPBYVALUE_TILING_DATA_H_
#define _CLIPBYVALUE_TILING_DATA_H_

#include <cstdint>

namespace NsClipByValue {
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t QUEUE_COUNT = 4;  // x、下界、上界、y
}

struct ClipByValueTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
