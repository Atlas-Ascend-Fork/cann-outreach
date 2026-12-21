/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现
 *
 * 包含三部分：
 *   1. namespace optiling : TilingFunc，计算并下发调度参数；
 *   2. namespace ge       : InferShape / InferDataType，形状与数据类型推导；
 *   3. namespace ops      : 算子原型注册（OpDef）。
 *
 * 算子功能：z = x + y（逐元素加法）。x / y / z 均为 2 维 [N2, N1]、float16、ND。
 * Tiling 策略：全局按 tile 切分，tile 均分到多个 AI Core，每核负责连续的一段 tile；
 *              tile 数不足以铺满时自动减少使用的核数，尾核少做、空核直接退出。
 */

#include <cstddef>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "add_custom_tiling.h"

namespace {
// 平台信息不可用时的兜底核数（正式环境由 PlatformAscendC 读取真实向量核数）。
constexpr uint32_t DEFAULT_CORE_NUM = 8U;
constexpr uint32_t MAX_UINT32 = 0xFFFFFFFFU;

// 向上取整除法：CeilDiv(10, 4) = 3。
inline uint32_t CeilDiv(uint32_t dividend, uint32_t divisor)
{
    return (divisor == 0U) ? 0U : ((dividend + divisor - 1U) / divisor);
}

// 向上对齐到 align 的整数倍（align 为 2 的幂）：AlignUp(100, 16) = 112。
inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (align == 0U) ? value : ((value + align - 1U) / align * align);
}
}  // namespace

namespace optiling {

/**
 * @brief add_custom 的 Tiling 函数
 *
 * 1. 由输入 x 的 StorageShape 求元素总数 totalLength = N2 * N1；
 * 2. 取 tileLength（不超过 ADD_CUSTOM_TILE_LENGTH 且 32B 对齐），得到 totalTiles；
 * 3. 以向量核数为基础切分核间任务，得到 blockDim 与 tilesPerCore；
 * 4. 将调度参数写入 AddCustomTilingData 并下发，本算子无需 workspace。
 */
ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ------------------------------------------------------------------
    // 1. 形状校验与总元素数计算
    // ------------------------------------------------------------------
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *yShape = context->GetInputShape(1);
    if ((xShape == nullptr) || (yShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xStorageShape = xShape->GetStorageShape();
    // 本算子只支持 2 维张量 [N2, N1]。
    if (xStorageShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }

    const int64_t totalSize = xStorageShape.GetShapeSize();
    // 逐元素加法要求 x、y 元素个数完全一致。
    if (yShape->GetStorageShape().GetShapeSize() != totalSize) {
        return ge::GRAPH_FAILED;
    }
    // 空张量、动态 shape（-1）以及超出 32 位寻址范围的场景不支持。
    if ((totalSize <= 0) || (totalSize > static_cast<int64_t>(MAX_UINT32))) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(totalSize);

    // ------------------------------------------------------------------
    // 2. 按 tile 切分：单 tile 不超过上限，且按 32B 对齐
    // ------------------------------------------------------------------
    uint32_t tileLength = ADD_CUSTOM_TILE_LENGTH;
    if (totalLength < tileLength) {
        tileLength = AlignUp(totalLength, ADD_CUSTOM_ALIGN_NUM);
    }
    const uint32_t totalTiles = CeilDiv(totalLength, tileLength);

    // ------------------------------------------------------------------
    // 3. 多核切分：优先用满向量核，tile 数不足时减少核数避免空核
    // ------------------------------------------------------------------
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t coreNum = (platform == nullptr) ? 0U : platform->GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = DEFAULT_CORE_NUM;
    }

    uint32_t blockDim = (totalTiles < coreNum) ? totalTiles : coreNum;
    if (blockDim == 0U) {
        blockDim = 1U;
    }
    const uint32_t tilesPerCore = CeilDiv(totalTiles, blockDim);
    // 均分后重新折算实际使用的核数（例如 totalTiles=10、coreNum=8 时为 5 核，每核 2 块）。
    blockDim = CeilDiv(totalTiles, tilesPerCore);

    // ------------------------------------------------------------------
    // 4. 下发 tiling 数据
    // ------------------------------------------------------------------
    context->SetBlockDim(blockDim);

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tilesPerCore(tilesPerCore);
    tiling.set_totalTiles(totalTiles);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 逐元素加法只在片上内存中计算，不需要额外 workspace。
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0U;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief 形状推导：z 与 x 同形，且要求 x、y 均为 2 维且完全同形
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if ((xShape == nullptr) || (yShape == nullptr) || (zShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    if ((xShape->GetDimNum() != 2U) || (yShape->GetDimNum() != 2U)) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < xShape->GetDimNum(); ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }

    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：z 与 x 同数据类型（float16）
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const ge::DataType inputDataType = context->GetInputDataType(0);
    return context->SetOutputDataType(0, inputDataType);
}

}  // namespace ge

namespace ops {

/**
 * @brief add_custom 算子原型定义
 *
 * 输入 x、y，输出 z；均为 float16、ND 格式。注册形状/数据类型推导与 Tiling 函数，
 * 并声明目标 AI 处理器系列（需与 build.sh 传入的 -t 参数保持一致）。
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
