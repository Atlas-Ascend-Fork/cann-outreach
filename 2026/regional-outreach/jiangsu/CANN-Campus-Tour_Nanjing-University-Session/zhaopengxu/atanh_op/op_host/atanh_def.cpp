/**
 * @file atanh_def.cpp
 * @brief atanh 算子注册（op_host 侧：注册 tiling 函数）
 *
 * 算子名 Atanh 是自定义算子在 CANN 中的唯一名称；
 * kernel 入口为小写 atanh（见 op_kernel/atanh_ascendc.cpp）。
 */
#include "operator/register/operator_register.h"

namespace optiling {
int32_t AtanhTiling(const ge::CNodePtr &cnode, operator::TilingData *tiling, aclrtStream_t stream);
}  // namespace optiling

REGISTER_OPERATOR(Atanh, .tiling = optiling::AtanhTiling);
