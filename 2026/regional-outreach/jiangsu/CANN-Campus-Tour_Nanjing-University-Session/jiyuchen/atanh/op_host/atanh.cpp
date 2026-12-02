// op_host/atanh.cpp : 主机侧算子定义(InferShape/Tiling/注册)
#include "atanh_tiling.h"
#include "register/op_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace ops {

constexpr uint32_t BLOCK_DIM = 8;   // 使用的 AI Core 数
constexpr uint32_t TILE_NUM  = 8;   // 每 core 内分块次数
constexpr uint32_t MIN_TILE_LENGTH = 128;

// ---------------- 推导输出 shape ----------------
static ge::graphStatus AtanhInferShape(gert::InferShapeContext *context)
{
    // 输入输出同 shape: [N4, N3, N2, N1], ND
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

// ---------------- Tiling 计算 ----------------
static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (int64_t i = 0; i < xShape->GetDimNum(); i++) {
        totalLength *= static_cast<uint32_t>(xShape->GetDim(i));
    }

    auto platformInfo = platform_ascendc::PlatformAscendC::GetInstance(context->GetNodeType());
    auto blockDim = std::min(BLOCK_DIM, platformInfo.GetCoreNumAiv());

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    context->SetBlockDim(blockDim);
    context->SetTilingKey(1);
    tiling.SaveToBuffer(context->GetRawTilingDataPointer(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

namespace ge {
using namespace ops;
REGISTER_OP(Atanh)
    .Input("x")
      .DataType({ge::DT_FLOAT16})
      .DataFormat({ge::FORMAT_ND})
    .Output("z")
      .DataType({ge::DT_FLOAT16})
      .DataFormat({ge::FORMAT_ND})
    .InferShape(AtanhInferShape)
    .Tiling(AtanhTilingFunc);
}
