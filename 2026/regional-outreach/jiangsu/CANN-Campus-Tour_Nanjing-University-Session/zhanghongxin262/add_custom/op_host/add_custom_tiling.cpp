/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 Tiling 计算实现（Host 侧）
 *
 * 策略：将输入张量按元素总数在一维上展开，均分到各 AICore；
 * 每个 core 内部再按 MAX_TILE_SIZE 分块做 MTE2 搬运。
 * 计算结果写入 AddCustomTilingData，序列化后随任务下发 Kernel 侧。
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform.h"
#include "tiling/tiling_base.h"
#include "utils/log_util.h"

namespace {
// 单次 MTE2 搬运的最大元素数（32768 * 2B = 64KB，适配 A1 容量）
constexpr uint32_t MAX_TILE_SIZE = 32768;
}  // namespace

namespace ge {
namespace {

// Tiling 计算入口：框架在算子调度阶段调用，填充下发给 Kernel 的 Tiling 数据
bool AddCustomCalculateTiling(AddCustomTilingData *tilingData,
                              const OptilingContext &tilingContext)
{
    if (tilingData == nullptr) {
        GE_LOG(UTILS, WARN, "add_custom tilingData is nullptr");
        return false;
    }
    if (tilingContext.GetInputSize() < 2 || tilingContext.GetOutputSize() < 1) {
        GE_LOG(UTILS, WARN, "add_custom input/output size invalid");
        return false;
    }

    // 1. 读取输入 x 的 shape，计算总元素数
    const auto &xDesc = tilingContext.GetInputDesc(0);
    const auto &xShape = xDesc->GetShape();
    if (xShape.GetDimCount() != 2) {
        GE_LOG(UTILS, WARN, "add_custom only supports 2-D input, got %u dim",
               xShape.GetDimCount());
        return false;
    }
    const uint32_t dim0 = xShape.GetDim(0);
    const uint32_t dim1 = xShape.GetDim(1);
    const uint32_t totalLength = dim0 * dim1;
    if (totalLength == 0) {
        GE_LOG(UTILS, WARN, "add_custom input is empty");
        return false;
    }

    // 2. 获取本算子调度到的 AICore 数量
    uint32_t coreNum = tilingContext.GetPlatform().GetAicoreNum();
    if (coreNum == 0) {
        coreNum = 1;
    }

    // 3. 计算每 core 元素数（向上取整）与单块搬运大小
    const uint32_t coreLen = (totalLength + coreNum - 1) / coreNum;
    const uint32_t tileSize = (coreLen < MAX_TILE_SIZE) ? coreLen : MAX_TILE_SIZE;

    // 4. 写入 Tiling 数据结构（随任务序列化下发 Kernel 侧）
    tilingData->SetBlockDim(coreNum);
    tilingData->SetTotalLength(totalLength);
    tilingData->SetCoreLen(coreLen);
    tilingData->SetTileSize(tileSize);
    return true;
}

}  // namespace

// 导出 Tiling 计算函数供算子注册（add_custom.cpp）引用
bool AddCustomCalculateTilingEntry(AddCustomTilingData *tilingData,
                                   const OptilingContext &tilingContext)
{
    return AddCustomCalculateTiling(tilingData, tilingContext);
}

}  // namespace ge
