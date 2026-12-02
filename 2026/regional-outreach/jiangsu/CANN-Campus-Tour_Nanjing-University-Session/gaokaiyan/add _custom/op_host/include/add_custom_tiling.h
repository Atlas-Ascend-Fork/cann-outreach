/**
 * @file    add_custom_tiling.h
 * @brief   add_custom 算子的 Tiling 数据结构（Host 与 Kernel 共享，必须布局一致）。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling/platform.h"  // TilingData 基类

namespace optiling {
namespace add_custom {

/**
 * @brief add_custom 算子的 Tiling 数据。
 *
 * Host 侧在 AddCustomImpl::Tiling() 中填充，Kernel 侧在 add_custom_kernel 中读取。
 * 注意：两侧必须包含同一头文件，保证内存布局完全一致。
 *
 * 切分规则（与 Host 端 Tiling 一致）：
 *   - 总元素数 total = N2 * N1
 *   - blockDim     = min(kMaxBlockDim, total)         // 满块元素数
 *   - blockNum     = ceil(total / blockDim)           // 块总数
 *   - tailBlockDim = total - (blockNum - 1) * blockDim // 尾块元素数（可能 <= blockDim）
 */
struct AddCustomTiling : public TilingData {
    uint32_t blockNum = 0;      //!< 块总数
    uint32_t blockDim = 0;      //!< 满块元素数（float16）
    uint32_t tailBlockDim = 0;  //!< 尾块元素数（可能小于等于 blockDim）
};

}  // namespace add_custom
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
