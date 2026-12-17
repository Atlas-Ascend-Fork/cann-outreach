/*!
 * \file clip_by_value_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CLIPBYVALUE_TILING_DATA_H_
#define _CLIPBYVALUE_TILING_DATA_H_

namespace NsClipByValue {
constexpr int64_t kElements = 8 * 2048;
constexpr int64_t kFixedHalfLength = 4096;
constexpr int64_t kFixedFloatLength = 2048;
} // namespace NsClipByValue

struct ClipByValueTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};
#endif
