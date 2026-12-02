/**
 * @file add_custom_tiling.h
 * @brief AddCustom 算子 Host 侧 Tiling 计算接口
 *
 * Tiling 的作用：把「总元素数」翻译成「多少个核、每个核做多少、每次搬多少」，
 * 结果通过 AddCustomTilingData 传给 Kernel，Kernel 侧不再做任何规模决策。
 *
 * 这里把 tiling 计算抽成不依赖框架上下文的纯函数（CalcAddCustomTiling），
 * 便于单独推演和单元验证；与 gert::TilingContext 的交互放在 add_custom.cpp 中。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "../op_kernel/add_custom_tiling_data.h"

namespace optiling {

// ---- 与硬件/数据规格相关的约束（float16）----
constexpr uint32_t ADD_CUSTOM_BYTE_ALIGN = 32;                                       // MTE2/MTE3 搬运最小对齐粒度 32B
constexpr uint32_t ADD_CUSTOM_ELEM_ALIGN = ADD_CUSTOM_BYTE_ALIGN / sizeof(uint16_t);  // 32B = 16 个 half
constexpr uint32_t ADD_CUSTOM_MIN_ELEM_PER_CORE = 4096;                              // 每核最少元素数，数据量小时不硬拆核
constexpr uint32_t ADD_CUSTOM_MAX_TILE_ELEM = 8192;                                  // 单次搬运上限 8192 * 2B = 16KB

/**
 * @brief 计算 AddCustom 的切分参数
 *
 * @param totalLength 元素总数 N2 * N1
 * @param coreNum     平台可用的 AIV 核数（<=0 或异常值按 1 处理）
 * @param tilingData  [out] 输出结构，函数内会覆盖 totalLength / blockLength / tileLength / tileNum
 * @param blockDim    [out] 实际启动的核数
 *
 * @return true  切分成功
 * @return false 入参非法（空张量、规模超出 uint32 表达范围）
 */
bool CalcAddCustomTiling(uint64_t totalLength, uint32_t coreNum,
                         AddCustomTilingData &tilingData, uint32_t &blockDim);

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
