/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 Tiling 函数实现
 * 
 * 该文件实现 add_custom 算子的 Tiling 逻辑，负责：
 * 1. 解析输入输出 Shape 信息
 * 2. 根据硬件规格计算最优分块策略
 * 3. 将 Tiling 参数传递给 Kernel
 */

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"

namespace optiling {

/**
 * @brief add_custom 算子 Tiling 函数
 * 
 * @param context 编译上下文，包含 Shape 推导结果和硬件信息
 * @param tilingInput 输入张量信息
 * @param tilingOutput 输出张量信息
 * @return ge::graphSuccess 成功，其他值表示失败
 * 
 * Tiling 策略：
 * - 将 2D 张量视为 1D 连续内存进行计算
 * - 根据核数将数据均分到各核
 * - 考虑单核处理能力限制，必要时进行二次分块
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // 1. 获取输入输出 Shape 信息
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* yShape = context->GetInputShape(1);
    const gert::StorageShape* zShape = context->GetOutputShape(0);
    
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return ge::graphFailed;
    }
    
    // 2. 验证输入 Shape 有效性（2维）
    const auto& xDims = xShape->GetStorageShape().GetShape();
    const auto& yDims = yShape->GetStorageShape().GetShape();
    const auto& zDims = zShape->GetStorageShape().GetShape();
    
    if (xDims.GetSize() != 2 || yDims.GetSize() != 2 || zDims.GetSize() != 2) {
        return ge::graphFailed;  // 仅支持2维输入
    }
    
    // 3. 获取各维度大小
    uint64_t N1_x = xDims.GetDim(1);  // 内层维度
    uint64_t N2_x = xDims.GetDim(0);  // 外层维度
    uint64_t N1_y = yDims.GetDim(1);
    uint64_t N2_y = yDims.GetDim(0);
    uint64_t N1_z = zDims.GetDim(1);
    uint64_t N2_z = zDims.GetDim(0);
    
    // 4. 验证 Shape 一致性
    if (N2_x != N2_y || N2_x != N2_z || N1_x != N1_y || N1_x != N1_z) {
        return ge::graphFailed;  // 输入输出 Shape 不一致
    }
    
    // 5. 计算总元素数
    uint64_t totalElements = N2_x * N1_x;
    if (totalElements == 0) {
        return ge::graphFailed;  // 空张量不支持
    }
    
    // 6. 获取硬件核数信息
    uint32_t coreNum = static_cast<uint32_t>(context->GetPlatformInfo()->GetSocInfo()->GetCoreNum());
    if (coreNum == 0) {
        coreNum = 1;  // 默认单核
    }
    
    // 7. 计算每核处理元素数
    uint32_t perCoreNum = static_cast<uint32_t>((totalElements + coreNum - 1) / coreNum);
    
    // 8. 设置 Tiling 参数
    auto tilingData = context->GetTilingData<AddCustomTiling>();
    if (tilingData == nullptr) {
        return ge::graphFailed;
    }
    
    tilingData->set_totalElements(static_cast<uint32_t>(totalElements));
    tilingData->set_coreNum(coreNum);
    tilingData->set_perCoreNum(perCoreNum);
    tilingData->set_inputSize(perCoreNum);  // 单核单次处理大小
    
    // 9. 设置 Block 维度信息（用于 Kernel 侧索引计算）
    context->SetBlockDim(coreNum);
    
    // 10. 设置输入输出 Shape 到上下文（供 Kernel 使用）
    context->SetNbCols(N1_x);
    context->SetNbRows(N2_x);
    
    return ge::graphSuccess;
}

} // namespace optiling

using namespace optiling;

/**
 * @brief 算子 Tiling 注册函数
 * 
 * 将 TilingFunc 注册到框架，供编译时调用
 */
ge::graphStatus AddCustomTiling(gert::TilingContext* context)
{
    return TilingFunc(context);
}