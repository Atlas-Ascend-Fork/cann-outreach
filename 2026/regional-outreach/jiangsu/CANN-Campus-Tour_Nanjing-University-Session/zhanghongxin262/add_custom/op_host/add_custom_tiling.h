/**
 * @file add_custom_tiling.h
 * @brief add_custom 算子 Tiling 数据访问接口（由 TILING_DATA_DEF 宏族生成）
 *
 * 依赖 add_custom.proto 经 protoc 生成的 add_custom_tiling.pb.h，
 * 为 Host 侧 (CalculateTiling) 与 Kernel 侧 (add_custom.asc) 提供
 * 统一的 Get/Set 访问接口。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "tiling.h"
#include "tiling/tiling_base.h"
#include "add_custom_tiling.pb.h"

// Tiling 数据 key，需与 add_custom.yaml 中 tiling_key 保持一致
constexpr char TILING_KEY_DEF[] = "AddCustom";

// 按 add_custom.proto 中的字段生成访问接口：
//   SetBlockDim/GetBlockDim, SetTotalLength/GetTotalLength,
//   SetCoreLen/GetCoreLen,     SetTileSize/GetTileSize
TILING_DATA_DEF_BEGIN(AddCustomTilingData)
TILING_DATA_DEF_SETTER(uint32_t, blockDim)
TILING_DATA_DEF_SETTER(uint32_t, totalLength)
TILING_DATA_DEF_SETTER(uint32_t, coreLen)
TILING_DATA_DEF_SETTER(uint32_t, tileSize)
TILING_DATA_DEF_END

#endif  // ADD_CUSTOM_TILING_H
