/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现：Tiling 函数与注册
 *
 * 算子功能：z = x + y（两个输入张量逐元素加法）
 * 数据类型：float16；数据格式：ND；形状：2 维 [N2, N1]
 *
 * 实现要点：
 *   1. Tiling 函数从 OperatorDesc 中读取 x / y 的形状，计算各张量元素个数；
 *   2. 通过 platform::Platform 获取当前芯片 AI Core 数量；
 *   3. 切分策略：总元素按 Core 均分，余数元素由最后一个 Core 承担，
 *      Kernel 侧根据 GetBlockDim()（Core 序号）自行计算本 Core 的
 *      处理区间 [offset, offset + curSize)。
 */
#include "register/op_def_registry.h"
#include "tiling/base/optiling.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform.h"

#include "add_custom_tiling.h"

namespace ge
{

/**
 * @brief 注册用 Tiling 结构
 *
 * 继承 optiling::TilingData 以便 Tiling 框架统一分配与序列化内存；
 * 成员字段与 add_custom_tiling.h 中的 AddCustomTilingData 保持
 * 字段名、类型、顺序完全一致，保证 Kernel 侧 reinterpret_cast 读取正确。
 */
struct AddCustomTilingDataReg : public optiling::TilingData
{
    uint64_t xSize{0};
    uint64_t ySize{0};
    uint64_t zSize{0};
    uint64_t totalSize{0};
    uint32_t coreCount{1};
};

/**
 * @brief 计算张量元素个数
 *
 * @param desc  张量描述
 * @return      元素个数；获取形状失败时返回 0
 */
static uint64_t GetTensorElemCount(const TensorDescPtr &desc)
{
    if (desc == nullptr) {
        return 0;
    }
    auto shape = desc->GetShape();
    uint64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        count *= static_cast<uint64_t>(shape[i]);
    }
    return count;
}

/**
 * @brief add_custom Tiling 函数
 *
 * @param opDesc      算子描述（含输入/输出张量信息）
 * @param tilingData  Tiling 数据（框架分配，需在此填充）
 * @return            true 表示 Tiling 成功
 */
static bool AddCustomTilingFunc(const ge::OperatorDesc &opDesc, optiling::TilingData &tilingData)
{
    auto *tiling = static_cast<AddCustomTilingDataReg *>(&tilingData);

    // 1. 输入 x 元素个数
    uint64_t xCount = GetTensorElemCount(opDesc.GetTensorDesc(0));
    if (xCount == 0) {
        return false;
    }

    // 2. 输入 y 元素个数（与 x 必须一致，不支持广播）
    uint64_t yCount = GetTensorElemCount(opDesc.GetTensorDesc(1));
    if (yCount == 0 || xCount != yCount) {
        return false;
    }

    // 3. 输出 z 元素个数
    uint64_t zCount = GetTensorElemCount(opDesc.GetTensorDesc(2));
    if (zCount != xCount) {
        return false;
    }

    tiling->xSize = xCount;
    tiling->ySize = yCount;
    tiling->zSize = zCount;
    tiling->totalSize = xCount;

    // 4. 获取芯片 AI Core 数量（按设备 0 查询）
    uint32_t coreCount = platform::Platform::GetInstance().GetCoreCount(platform::Platform::DEVICE_ID_DEFAULT);
    tiling->coreCount = (coreCount > 0) ? coreCount : 1;

    return true;
}

// Tiling 函数注册：第一个参数必须与算子名（AddCustom）完全一致，
// GE 框架在调度算子时按算子名查找对应 Tiling 函数。
namespace
{
const ge::OptilingRegistry<AddCustomTilingDataReg> addCustomTilingReg("AddCustom", AddCustomTilingFunc);
}

} // namespace ge
