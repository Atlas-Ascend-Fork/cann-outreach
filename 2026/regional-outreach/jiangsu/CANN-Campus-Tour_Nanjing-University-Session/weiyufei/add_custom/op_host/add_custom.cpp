/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * add_custom 算子 Host 侧实现（CANN 8.x 自定义算子工程）
 *
 * 功能  : 逐元素加法  z = x + y
 * 输入  : x, y  float16, ND, 2 维 [N2, N1]
 * 输出  : z     float16, ND, 2 维 [N2, N1]（与输入同形）
 *
 * 本文件包含三部分:
 *   1) Tiling 函数  : 校验 shape -> 计算核间/核内切分参数 -> 序列化 tiling buffer
 *   2) shape/dtype 推导 : 输出 z 的 shape 与 dtype 均等于输入 x
 *   3) 算子原型注册  : 声明输入/输出的 dtype 与 format, 关联上述函数
 *
 * 编译方式见工程根目录 CMakeLists.txt 与 build.sh。
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "add_custom_tiling.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace {

// 向量访存以 32 字节为最小块; float16 每块 16 个元素。
constexpr uint32_t kFloat16ElementsPerBlock = 32U / sizeof(uint16_t);
// 单块（tile）最大元素数, 防止 UB 缓冲超限。
constexpr uint32_t kMaxTileLength = 8192U;

inline uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(value) + divisor - 1U) / divisor);
}

inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return static_cast<uint32_t>(
        static_cast<uint64_t>(CeilDiv(value, alignment)) * alignment);
}

// add_custom 仅接受两个维度完全相同的 2 维张量 [N2, N1]。
ge::graphStatus ValidateShapePair(const gert::Shape& xShape, const gert::Shape& yShape)
{
    if (xShape.GetDimNum() != 2U || yShape.GetDimNum() != 2U) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0U) != yShape.GetDim(0U) ||
        xShape.GetDim(1U) != yShape.GetDim(1U)) {
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0U) < 0 || xShape.GetDim(1U) < 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1) Tiling 函数
// ---------------------------------------------------------------------------
namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr ||
        context->GetInputShape(0U) == nullptr ||
        context->GetInputShape(1U) == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& xShape = context->GetInputShape(0U)->GetOriginShape();
    const gert::Shape& yShape = context->GetInputShape(1U)->GetOriginShape();
    if (ValidateShapePair(xShape, yShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t shapeSize = xShape.GetShapeSize();
    if (shapeSize > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(shapeSize);

    // 按平台实际 AI Core 数决定核间并行度。
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }

    // 每个核的处理长度向上对齐到 32 字节边界, 保证核起点地址对齐,
    // 使 kernel 中的 DataCopyPad 可以按对齐块高效搬运。
    uint32_t blockDim = std::min(coreNum, CeilDiv(totalLength, kFloat16ElementsPerBlock));
    if (blockDim == 0U) {
        blockDim = 1U;
    }
    uint32_t blockLength = AlignUp(CeilDiv(totalLength, blockDim), kFloat16ElementsPerBlock);
    if (blockLength == 0U) {
        blockLength = kFloat16ElementsPerBlock;
    }
    const uint32_t tileLength = std::min(blockLength, kMaxTileLength);

    context->SetBlockDim(blockDim);

    // 本算子不使用额外 workspace。
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0U;
    }

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);

    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

// ---------------------------------------------------------------------------
// 2) shape / dtype 推导: 输出 z 与输入 x 同形同类型
// ---------------------------------------------------------------------------
namespace ge {

static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0U);
    const gert::Shape* yShape = context->GetInputShape(1U);
    gert::Shape* zShape = context->GetOutputShape(0U);
    if (xShape == nullptr || yShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (ValidateShapePair(*xShape, *yShape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto xDataType = context->GetInputDataType(0U);
    const auto yDataType = context->GetInputDataType(1U);
    if (xDataType != DT_FLOAT16 || yDataType != DT_FLOAT16) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0U, DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

// ---------------------------------------------------------------------------
// 3) 算子原型注册
// ---------------------------------------------------------------------------
namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // 输入 x: 必选, float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y: 必选, float16, ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z: 必选, float16, ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        // 注册目标 AI 处理器型号; 换平台时请同步修改（如 ascend910 / ascend310p）。
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops