#include "register/op_def_registry.h"
#include "log/log.h"
#include "lib/platform/platform_ascendc.h"
#include "atanh_tiling.h"

using namespace ge;
namespace optiling {

constexpr uint32_t MIN_TILE_LENGTH = 8;      // half 类型下 32B 对应的最小元素数
constexpr uint32_t MAX_TILE_LENGTH = 16384;  // 单个 tile 最大元素数，避免超出 UB 容量

/**
 * 输入输出 shape 推导：输出 shape 与输入 shape 完全一致
 */
static ge::graphStatus InferShapeAtanh(gert::InferShapeContext* context)
{
    OP_LOGD("atanh", "InferShapeAtanh begin.");
    auto inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        OP_LOGE("atanh", "input shape is null.");
        return ge::GRAPH_FAILED;
    }
    *context->GetOutputShape(0) = inShape->GetOriginShape();
    OP_LOGD("atanh", "InferShapeAtanh end.");
    return ge::GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输入输出均为 float16
 */
static ge::graphStatus InferDataTypeAtanh(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling 实现：按核数均分 4 维 ND 数据，每核再按 tileLength 切分
 */
static ge::graphStatus AtanhTilingFunc(gert::TilingContext* context)
{
    OP_LOGD("atanh", "AtanhTilingFunc begin.");

    // 计算总元素个数：[N4, N3, N2, N1]
    auto shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t totalSize = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        uint32_t dim = static_cast<uint32_t>(shape.GetDim(i));
        if (dim == 0) {
            OP_LOGE("atanh", "dim is zero, invalid shape.");
            return ge::GRAPH_FAILED;
        }
        totalSize *= dim;
    }

    // 计算核数
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint32_t blockDim = (totalSize < coreNum) ? totalSize : coreNum;
    if (blockDim == 0) {
        blockDim = 1;
    }

    // 每核处理元素数与单 tile 大小
    uint32_t perCoreSize = (totalSize + blockDim - 1) / blockDim;
    uint32_t tileLength = (perCoreSize > MAX_TILE_LENGTH) ? MAX_TILE_LENGTH : perCoreSize;
    // tileLength 向下对齐到 MIN_TILE_LENGTH，保证 half 类型搬运对齐
    tileLength = (tileLength / MIN_TILE_LENGTH) * MIN_TILE_LENGTH;
    if (tileLength == 0) {
        tileLength = MIN_TILE_LENGTH;
    }

    AtanhTilingData tiling;
    tiling.set_totalSize(totalSize);
    tiling.set_perCoreSize(perCoreSize);
    tiling.set_tileLength(tileLength);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    OP_LOGD("atanh", "AtanhTilingFunc end. totalSize=%u, blockDim=%u, perCoreSize=%u, tileLength=%u",
            totalSize, blockDim, perCoreSize, tileLength);
    return ge::GRAPH_SUCCESS;
}

} // namespace optanh

/**
 * 注册算子：算子名 atanh，单输入单输出
 */
namespace ge {
static ge::OperatorDef RegisterAtanhOp()
{
    ge::OperatorDef opDef;
    opDef.SetName("atanh");
    opDef.AddInputDesc("x", ge::TensorDesc({ge::ANY_DIM, ge::ANY_DIM, ge::ANY_DIM, ge::ANY_DIM},
                                           ge::FORMAT_ND, ge::DT_FLOAT16));
    opDef.AddOutputDesc("y", ge::TensorDesc({ge::ANY_DIM, ge::ANY_DIM, ge::ANY_DIM, ge::ANY_DIM},
                                            ge::FORMAT_ND, ge::DT_FLOAT16));
    opDef.SetAttr("dtype", ge::AttrValue::create<ge::DataType>(ge::DT_FLOAT16));
    return opDef;
}
} // namespace ge

IMPL_OP(atanh)
    .InferShape(optiling::InferShapeAtanh)
    .InferDataType(optiling::InferDataTypeAtanh)
    .Tiling(optiling::AtanhTilingFunc);
