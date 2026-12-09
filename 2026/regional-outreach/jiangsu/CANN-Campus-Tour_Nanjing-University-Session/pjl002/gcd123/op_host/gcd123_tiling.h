/**
 * gcd123 算子 TilingData 定义（Host 侧与 Kernel 侧共用）
 *
 * 字段说明：
 *   outTotal    - 广播后输出张量 out 的元素总数
 *   outShape    - 广播后输出 Shape [N4, N3, N2, N1]
 *   selfShape   - 输入 self 的 Shape（右侧对齐的 4 维补全形式，广播缺失的前导维补 1）
 *   otherShape  - 输入 other 的 Shape（同上）
 *
 * 注意：若工程骨架（msopgen 生成）将 tiling 头文件放在 op_kernel/ 目录，
 *       请将本文件放到该目录并保持文件名一致，两处内容相同，保留一份即可。
 */
#ifndef GCD123_TILING_H
#define GCD123_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(Gcd123TilingData)
  TILING_DATA_FIELD_DEF(int64_t, outTotal);        // 广播后输出总元素个数
  TILING_DATA_FIELD_DEF_ARR(int64_t, 4, outShape); // 广播后输出 Shape [N4, N3, N2, N1]
  TILING_DATA_FIELD_DEF_ARR(int64_t, 4, selfShape); // 输入 self Shape（4 维补全）
  TILING_DATA_FIELD_DEF_ARR(int64_t, 4, otherShape); // 输入 other Shape（4 维补全）
END_TILING_DATA_DEF;

// 注册算子 tiling 数据类到对应算子（第一个参数为算子类型名）
REGISTER_TILING_DATA_CLASS(gcd123, Gcd123TilingData)

} // namespace optiling

#endif // GCD123_TILING_H
