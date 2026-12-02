/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Tiling 参数定义 (Host / Kernel 共享头文件)
 *
 * 该文件被 op_host/add_custom.cpp 与 op_kernel/add_custom.cpp 共同包含:
 *   - Host 侧: 用 BEGIN_TILING_DATA_DEF 定义结构体并序列化保存;
 *   - Kernel 侧: 用 GET_TILING_DATA 反序列化读取。
 */
#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// AddCustomTilingData: add_custom 算子的 Tiling 参数
//   totalLength : 总计算数据量(元素个数), 2 维 [N2, N1] -> N2 * N1
//   tileNum     : 每个核上计算数据的分块个数(核内并行度)
BEGIN_TILING_DATA_DEF(AddCustomTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
END_TILING_DATA_DEF;

// 将 TilingData 结构体注册到 AddCustom 算子
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData)
}  // namespace optiling

#endif  // ADD_CUSTOM_TILING_H
