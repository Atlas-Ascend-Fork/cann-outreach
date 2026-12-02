/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 host 侧 Tiling 实现（CANN 8.x 自定义算子框架）
 *
 * 职责：
 *   - 校验输入张量 x、y 形状一致；
 *   - 计算 Tiling 数据（totalSize / blockNum），写入 TilingData 由框架下发至 kernel。
 */
#include "register/op_def_registry.h"

#include "add_custom_tiling.h"

class AddCustomTiling : public register::TilingBase {
public:
    int32_t AddCustomTiling(const register::TilingContext &context, const register::TilingData &tilingData);
};

// 算子名与 op_def JSON 中 name 保持一致
REGISTER_TILING_GEN_FUNCTION(add_custom, AddCustomTiling);

int32_t AddCustomTiling::AddCustomTiling(const register::TilingContext &context,
                                         const register::TilingData &tilingData)
{
    auto *xShape = context.GetTensorShape("x");
    auto *yShape = context.GetTensorShape("y");

    // 1. 由 x 的形状计算元素总数（N2 * N1）
    int64_t totalSize = 1;
    for (int32_t i = 0; i < xShape->GetDims(); ++i) {
        totalSize *= static_cast<int64_t>(xShape->GetDim(i));
    }

    // 2. 校验 y 的元素总数与 x 一致（算子约定两输入同形状，逐元素运算要求广播语义关闭）
    int64_t ySize = 1;
    for (int32_t i = 0; i < yShape->GetDims(); ++i) {
        ySize *= static_cast<int64_t>(yShape->GetDim(i));
    }
    if (ySize != totalSize) {
        return -1;  // x 与 y 形状不一致
    }
    if (totalSize <= 0 || totalSize > INT32_MAX) {
        return -1;  // 空张量或超出 int32 表达能力
    }

    // 3. 写入 Tiling 数据（字段顺序与 TilingParams 结构体一致）
    const uint32_t blockNum = context.GetBlockDim();  // 参与计算的 AI Core 数量
    tilingData.SetValue("totalSize", static_cast<int32_t>(totalSize));
    tilingData.SetValue("blockNum", static_cast<int32_t>(blockNum));
    return 0;
}
