/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Tiling 参数定义（Host / Kernel 共享头文件）
 *
 * Host 侧（op_host/add_custom.cpp）用 BEGIN_TILING_DATA_DEF 定义结构体并
 * 序列化保存; Kernel 侧（op_kernel/add_custom.cpp）用 GET_TILING_DATA
 * 反序列化读取。
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

// AddCustomTilingData: add_custom 算子的 Tiling 参数
//   totalLength : 总计算数据量（元素个数）, 2 维 [N2, N1] -> N2 * N1
//   blockLength : 每个 AI Core 分到的元素数（32 字节对齐向上取整）
//   tileLength  : 核内每次搬运/计算的分块元素数（<= UB 单块上限）
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
TILING_DATA_FIELD_DEF(uint32_t, totalLength);
TILING_DATA_FIELD_DEF(uint32_t, blockLength);
TILING_DATA_FIELD_DEF(uint32_t, tileLength);
END_TILING_DATA_DEF;

// 将 TilingData 结构体注册到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)

}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H