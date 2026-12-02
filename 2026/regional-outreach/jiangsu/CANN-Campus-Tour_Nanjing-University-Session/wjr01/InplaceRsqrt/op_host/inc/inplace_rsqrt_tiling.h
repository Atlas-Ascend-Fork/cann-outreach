/**
 * @file inplace_rsqrt_tiling.h
 * @brief InplaceRsqrt 的 Tiling 数据结构定义（Host 侧）。
 *
 * 注意：本头文件在 Host 侧（op_host/inc）与 Kernel 侧（op_kernel/src）各存一份，
 *       两侧的 InplaceRsqrtTilingData 结构体【字段顺序与大小必须一致】，
 *       否则 Host 计算出的 Tiling 无法被 Kernel 正确解析。修改时请同步两处。
 */
#ifndef INPLACE_RSQRT_TILING_H
#define INPLACE_RSQRT_TILING_H

#include <cstdint>

namespace inplace_rsqrt {

/**
 * InplaceRsqrt 的 Tiling 数据。
 * 由 Host 侧 Tiling 函数填充，经 TilingContext 的临时 Tiling 区传递到 Kernel。
 */
struct InplaceRsqrtTilingData {
    uint32_t blockDim;   ///< 使用的 AI Core（block）数量
    uint64_t totalCount; ///< 输入张量元素总数（所有 Core 之和）
    uint32_t blockLen;   ///< 单个 Core 负责处理的元素个数（向上取整）
};

/// TilingKey：Host 注册 / 绑定 Tiling 函数时的标识
constexpr uint64_t INPLACE_RSQRT_TILING_KEY = 110001;

}  // namespace inplace_rsqrt

#endif  // INPLACE_RSQRT_TILING_H
