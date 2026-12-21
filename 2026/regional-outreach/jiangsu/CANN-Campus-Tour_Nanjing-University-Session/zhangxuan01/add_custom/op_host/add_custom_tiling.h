/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子的 Tiling 数据结构（Host 侧与 Kernel 侧共享）
 *
 * 算子功能：z = x + y，逐元素加法；数据类型 float16，数据格式 ND，2 维形状 [N2, N1]。
 *
 * 本头文件同时参与两侧编译，因此只依赖 Host/Kernel 通用的 tilingdata 定义：
 *   - Host 侧：Tiling 函数填充 AddCustomTilingData，随 tiling 参数下发到 Kernel；
 *   - Kernel 侧：通过 GET_TILING_DATA 反序列化为同名结构体实例后读取字段。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// float16 在 UB 上按 32B 对齐，32B / sizeof(half) = 16 个元素。
// 单块搬入长度取该值的整数倍，可保证双缓冲下每块起始地址仍 32B 对齐。
constexpr uint32_t ADD_CUSTOM_ALIGN_NUM = 16U;

// 单次搬入 UB 的元素数上限：4096 * 2B = 8KB。
// UB 占用 = 3 个队列 * 双缓冲 * 8KB = 48KB，可完整驻留片上内存。
constexpr uint32_t ADD_CUSTOM_TILE_LENGTH = 4096U;

// Tiling 数据结构：字段顺序即两侧的序列化顺序，禁止随意调整。
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);   // x / y / z 的元素总数：N2 * N1
    TILING_DATA_FIELD_DEF(uint32_t, tileLength);    // 单个 tile 的元素数（32B 对齐）
    TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore);  // 每个 AI Core 负责的 tile 个数
    TILING_DATA_FIELD_DEF(uint32_t, totalTiles);    // 全局 tile 总数
END_TILING_DATA_DEF;

// 将 tiling 结构体与算子类型 AddCustom 绑定，供框架与 GET_TILING_DATA 使用。
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
