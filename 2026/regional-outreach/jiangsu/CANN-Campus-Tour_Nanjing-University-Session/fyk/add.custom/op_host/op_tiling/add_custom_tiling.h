// ------------------------------------------------------------------------------
// add_custom 算子 Tiling 公共头文件
//
// AddCustomTilingData 由 Host 侧 tiling 填充，Kernel 侧读取，二者共享本结构体。
// 所有切分参数均为 uint32_t，满足 float16 逐元素加法的需求。
// ------------------------------------------------------------------------------

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>
#include "tiling/base/tiling_base.h"
#include "tiling/base/tiling_data.h"

namespace ge {

struct AddCustomTilingData : public TilingBase {
    uint32_t totalSize;   // 张量总元素数 = N2 * N1
    uint32_t blockDim;    // 每个 block 的元素数（最后一个尾块除外）
    uint32_t blockNum;    // block 总数 = ceil(totalSize / blockDim)
    uint32_t tailDim;     // 最后尾块的元素数（无剩余时等于 blockDim）
};

// Host 侧 tiling 入口函数
// 返回值: 填充完成的 TilingBase*（成功）或 nullptr（失败）
__ge__ TilingBase* AddCustomTiling(uint32_t workspace, TilingData* tilingData, const TContext* context);

} // namespace ge

#endif // ADD_CUSTOM_TILING_H
