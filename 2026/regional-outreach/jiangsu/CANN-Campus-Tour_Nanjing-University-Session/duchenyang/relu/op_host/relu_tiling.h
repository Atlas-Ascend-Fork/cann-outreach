/**
 * Relu 算子 Tiling 数据定义文件（Host 侧与 Kernel 侧共用）
 *
 * 通过 BEGIN_TILING_DATA_DEF 宏定义 TilingData 结构体，并以算子名 Relu
 * 注册（REGISTER_TILING_DATA_CLASS）。Host 侧 Tiling 函数负责写入切分
 * 参数，Kernel 侧通过 GET_TILING_DATA 按同一布局读取，两侧字段布局
 * 必须保持一致。
 */
#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总计算数据量（4 维 shape 各维相乘，单位：元素个数）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核上总计算数据分块个数
END_TILING_DATA_DEF;

// 注册 tiling 数据到对应的算子
REGISTER_TILING_DATA_CLASS(Relu, TilingData)
}  // namespace optiling

#endif  // RELU_TILING_H
