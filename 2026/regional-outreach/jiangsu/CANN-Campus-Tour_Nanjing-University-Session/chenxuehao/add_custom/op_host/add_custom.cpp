/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：Tiling 计算、Shape/DataType 推导、算子原型注册。
 *
 * 算子功能：z = x + y，逐元素相加；x / y / z 均为 float16、ND 格式的二维张量。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "platform/platform_ascendc.h"

namespace optiling {

namespace {
// 单次搬运的元素个数：4096 * sizeof(half) = 8 KB，配合双缓冲占用约 48 KB UB。
constexpr uint32_t TILE_LENGTH = 4096;
// 每个核至少处理的元素数，避免小 shape 时启动过多空核。
constexpr uint32_t MIN_ELEMENTS_PER_CORE = 128;
}  // namespace

/**
 * @brief Tiling 函数：根据输入 shape 与平台核数计算执行策略。
 *
 * 计算内容：
 * 1. 把二维 shape [N2, N1] 展平，得到总元素数 totalLength；
 * 2. 依据平台 AIV 核数确定 blockDim；
 * 3. 填充 TilingData 并序列化，供 Kernel 侧读取。
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 解析输入 x 的 shape（本算子 x / y / z shape 相同）。
    const gert::StorageShape* xStorageShape = context->GetInputShape(0);
    if (xStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& xShape = xStorageShape->GetStorageShape();

    uint32_t totalLength = 1;
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        const int64_t dim = xShape.GetDim(i);
        if (dim <= 0) {
            // 动态 shape 场景下，框架会在 Tiling 前完成 shape 推导。
            return ge::GRAPH_FAILED;
        }
        totalLength *= static_cast<uint32_t>(dim);
    }
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 2. 获取 AI Core 的 AIV 核数，并对核数做上限约束。
    uint32_t coreNum = 8;
    const auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC platform(platformInfo);
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aivNum > 0) {
            coreNum = aivNum;
        }
    }

    uint32_t blockDim = coreNum;
    const uint32_t maxBlocks =
        (totalLength + MIN_ELEMENTS_PER_CORE - 1) / MIN_ELEMENTS_PER_CORE;
    if (blockDim > maxBlocks) {
        blockDim = maxBlocks;
    }
    if (blockDim > totalLength) {
        blockDim = totalLength;
    }
    if (blockDim == 0) {
        blockDim = 1;
    }

    // 3. 填充并序列化 TilingData。
    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_blockDim(blockDim);
    tiling.set_tileLength(TILE_LENGTH);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不使用 workspace。
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/** @brief 输出 z 的 shape 与输入 x 一致（逐元素运算不改变形状）。 */
static graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/** @brief 输出 z 的数据类型与输入 x 一致（float16）。 */
static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/** @brief 算子原型定义与注册。 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 入图场景使用的推导函数。
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        // 关联 Tiling 实现与 AI Core 配置。
        this->AICore().SetTiling(optiling::TilingFunc);
        // 请按实际环境替换为对应的昇腾 AI 处理器型号。
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
