/**
 * Relu 算子 Host 侧实现
 * 输入: x, 4维 float16 ND 格式, 形状如 [N4, N3, N2, N1]
 * 输出: y, 与输入同形状同类型
 */
#include "relu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

static ge::graphStatus ReluTilingFunc(gert::TilingContext* context) {
    // 获取输入形状 (4维)
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(xShape->GetStorageShape().GetDimNum() != 4,
        OP_LOGE(context->GetNodeName(), "input shape must be 4-dim [N4, N3, N2, N1]"),
        return ge::GRAPH_FAILED);

    ReluTilingData tiling;
    tiling.dim0 = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(0));
    tiling.dim1 = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(1));
    tiling.dim2 = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(2));
    tiling.dim3 = static_cast<uint32_t>(xShape->GetStorageShape().GetDim(3));
    tiling.dataTotal = tiling.dim0 * tiling.dim1 * tiling.dim2 * tiling.dim3;

    if (tiling.dataTotal == 0) {
        OP_LOGE(context->GetNodeName(), "input tensor is empty");
        return ge::GRAPH_FAILED;
    }

    // 根据平台获取可用核数
    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance();
    uint32_t totalCoreNum = platformInfo->GetCoreNumAiv();
    uint32_t coreNum = totalCoreNum;
    if (tiling.dataTotal < coreNum) {
        coreNum = tiling.dataTotal;
    }

    // 数据均分到各核, 前面的核略多
    uint32_t formerLength = (tiling.dataTotal + coreNum - 1) / coreNum;
    // 对齐到 32 字节 (float16: 16个元素)
    const uint32_t ALIGN_NUM = 16;
    formerLength = (formerLength + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    if (formerLength >= tiling.dataTotal) {
        formerLength = tiling.dataTotal;
        tiling.formerNum = 1;
        tiling.tailNum = 0;
        tiling.tailLength = 0;
    } else {
        tiling.formerNum = tiling.dataTotal / formerLength;
        uint32_t tailLength = tiling.dataTotal % formerLength;
        tiling.tailLength = tailLength;
        tiling.tailNum = (tailLength > 0) ? 1 : 0;
    }
    tiling.formerLength = formerLength;
    tiling.blockLength = formerLength;  // 大块长度

    context->SetBlockDim(coreNum);
    context->SetTilingKey(0);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(sizeof(ReluTilingData));

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShapeFunc(gert::InferShapeContext* context) {
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

// 注册算子
static ge::OpDefCreator ReluOpDef([]() {
    ge::OpDef opDef;
    opDef.SetOpType("Relu");
    opDef.SetInferFunc(ge::InferShapeFunc);
    opDef.AddAttr("dtype");
    opDef.AddAttr("format");
    ge::TensorDesc xDesc;
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetFormat(ge::FORMAT_ND);
    opDef.AddInput("x").SetTensorDesc(xDesc);
    opDef.AddOutput("y").SetTensorDesc(xDesc);
    return opDef;
});

namespace optiling {
IMPL_OP_OPTILING(Relu)
    .Tiling(ReluTilingFunc);
}  // namespace optiling
