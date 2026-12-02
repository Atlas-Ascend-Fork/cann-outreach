/*!
 * \file relu_tiling.h
 * \brief Relu 算子 TilingData 定义
 *
 * Host 侧 TilingFunc 填写该结构体并序列化下发，
 * Kernel 侧通过 GET_TILING_DATA 反序列化读取。
 */

#ifndef RELU_TILING_H
#define RELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 总元素数量，等于 4 维 Shape 各维乘积 N4*N3*N2*N1
  TILING_DATA_FIELD_DEF(uint32_t, blockLength);  // 每个核处理的元素数量（向上取整，尾块由核内处理）
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);      // 每个核内分片（tile）数量
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);   // 每个分片的元素数量（按 32B 对齐向上取整）
END_TILING_DATA_DEF;

// 将 TilingData 注册到 Relu 算子
REGISTER_TILING_DATA_CLASS(Relu, TilingData)

} // namespace optiling

#endif // RELU_TILING_H
