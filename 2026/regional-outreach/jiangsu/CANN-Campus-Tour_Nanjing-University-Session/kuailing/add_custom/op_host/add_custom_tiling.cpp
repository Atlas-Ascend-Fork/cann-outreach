/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 host 侧 Tiling 函数（TIK C++ 接口）
 *
 * 职责:
 *   1. 校验算子约束: x/y/z 均为 2 维 ND，数据类型 FP16，形状一致
 *   2. 计算元素总数 N2*N1 并写入 TilingData（kernel 入口从 GM 读回）
 *
 * 注意: TIK 注册宏在不同 CANN 版本可能略有差异，若编译报错，
 *       请以本机 ${ASCEND_HOME_PATH}/include/tikcpp 头文件为准微调。
 */

#include <memory>

#include "add_custom_tiling.h"

#include "tikcpp/context.h"
#include "tikcpp/operator.h"
#include "tikcpp/tensor.h"
#include "tikcpp/utils.h"
#include "tikcpp/utils/string_utils.h"

namespace tikcpp {
namespace op {
namespace add_custom {
namespace {

constexpr const char *kAddCustomTilingKey = "addCustomTilingKey";

/// 校验: 2D ND / FP16 / x,y,z 形状一致
void CheckShape(const Context &context, const TIKDataType *x, const TIKDataType *y, TIKDataType *z)
{
    if (x->GetShape().GetDims() != 2 || y->GetShape().GetDims() != 2 || z->GetShape().GetDims() != 2) {
        OP_LOGE(context, "add_custom: x/y/z 必须为 2 维 (ND)");
        return;
    }
    if (x->GetDataType() != TIK_FP16 || y->GetDataType() != TIK_FP16 || z->GetDataType() != TIK_FP16) {
        OP_LOGE(context, "add_custom: x/y/z 数据类型必须为 FP16");
        return;
    }
    if (!(x->GetShape() == y->GetShape()) || !(x->GetShape() == z->GetShape())) {
        OP_LOGE(context, "add_custom: x/y/z 形状不一致");
        return;
    }
}

/// Tiling 入口: 校验约束并产出 TilingData
void TilingFunc(const Context &context, const TIKDataType *x, const TIKDataType *y, TIKDataType *z)
{
    CheckShape(context, x, y, z);

    auto tiling = std::make_shared<AscendC::TilingData>();
    auto *tilingData = tiling->GetTilingData<add_custom::TilingData>();
    tilingData->size = static_cast<uint32_t>(x->GetShape().GetTotalSize());

    auto ret = context.SetTilingByKey(kAddCustomTilingKey, *tiling);
    (void)ret;
}

/// TIK 算子注册: 名称 add_custom，3 个数值型张量参数 (x, y, z)
TIK_OPERATOR_DECLARE(add_custom);
TIK_OPERATOR_CONSTRUCTOR(add_custom, TIKDataTypeNumber, TIKDataTypeNumber, TIKDataTypeNumber);
TIK_OPERATOR_REG(add_custom, TilingFunc, kAddCustomTilingKey);

}  // namespace
}  // namespace add_custom
}  // namespace op
}  // namespace tikcpp
