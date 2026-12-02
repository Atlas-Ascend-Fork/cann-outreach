#include "atanh_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kTileAlign = 128;
// 单个元素在 UB 上的开销：输入 fp16(2B) + 输出 fp16(2B) + 两份 fp32 中间量(4B + 4B)
constexpr uint32_t kBytesPerElement = 2 + 2 + 4 + 4;

uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *xStorageShape = context->GetInputShape(0);
    if (xStorageShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(xStorageShape->GetStorageShape().GetShapeSize());

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    uint32_t coreNum = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    uint32_t maxTileLength = static_cast<uint32_t>(ubSize / (kBytesPerElement * kBufferNum));
    maxTileLength = maxTileLength / kTileAlign * kTileAlign;
    if (maxTileLength < kTileAlign) {
        maxTileLength = kTileAlign;
    }

    uint32_t tileLength = (totalLength < maxTileLength) ? totalLength : maxTileLength;
    tileLength = CeilDiv(tileLength, kTileAlign) * kTileAlign;
    if (tileLength == 0) {
        tileLength = kTileAlign;
    }

    uint32_t tileNum = (totalLength == 0) ? 0 : CeilDiv(totalLength, tileLength);
    uint32_t blockDim = (tileNum < coreNum) ? tileNum : coreNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    const uint32_t tilesPerCore = (tileNum == 0) ? 0 : CeilDiv(tileNum, blockDim);

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tilesPerCore(tilesPerCore);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Atanh);
}  // namespace ops
