#include "atanh_tiling.h"

#include <algorithm>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace ge {

// 算子功能：逐元素计算反双曲正切 y = atanh(x)，x 需在 (-1, 1) 内。
// Shape 推导：输出与输入形状完全一致，即 [N4, N3, N2, N1]。
static ge::graphStatus InferShapeFunc(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace optiling {

// Tiling 策略：按 tileDataNum 切分总数据量，均摊到多个 Vector 核，
// 每个核处理 perCoreDataLen（为 tileDataNum 整数倍），最后一个核覆盖剩余数据。
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLen = 1;
    for (int64_t d : inputShape->GetStorageShape().GetDims()) {
        totalLen *= static_cast<uint32_t>(d);
    }

    // 单次流水处理 8192 个元素（float16）
    const uint32_t tileDataNum = 8192U;

    // 核数上限取自平台信息，取不到时退化为 8
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t maxCoreNum = platformInfo.GetCoreNumAiv();
    if (maxCoreNum == 0) {
        maxCoreNum = 8U;
    }

    uint32_t blockDim = (totalLen + tileDataNum - 1) / tileDataNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    if (blockDim > maxCoreNum) {
        blockDim = maxCoreNum;
    }

    uint32_t perCoreDataLen = (totalLen + blockDim - 1) / blockDim;
    perCoreDataLen = ((perCoreDataLen + tileDataNum - 1) / tileDataNum) * tileDataNum;

    context->SetBlockDim(blockDim);

    AtanhTilingData tilingData;
    tilingData.set_totalLen(totalLen);
    tilingData.set_tileDataNum(tileDataNum);
    tilingData.set_perCoreDataLen(perCoreDataLen);

    if (tilingData.SaveToBuffer(context->RawTilingData()->GetData(),
                                context->RawTilingData()->GetSize()) == false) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

// 注册算子：一个输入 x、一个输出 y，TilingFunc 与 InferShapeFunc 绑定
IMPL_OP(Atanh)
    .InferShape(ge::InferShapeFunc)
    .Tiling(optiling::TilingFunc);

} // namespace ops
