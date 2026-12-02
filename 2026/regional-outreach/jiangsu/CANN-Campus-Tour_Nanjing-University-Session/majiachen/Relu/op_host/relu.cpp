#include "relu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"

#include <cstring>

using namespace ge;

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;                              // 32B 对齐
constexpr uint32_t ALIGN_NUM  = BLOCK_SIZE / sizeof(uint16_t);   // fp16 = 2B, 16 元素对齐
constexpr uint32_t CORE_NUM_MAX = 50;                            // 默认最大使用核数

static graphStatus TilingFunc(gert::TilingContext *context)
{
    ReluTilingData tiling;

    // ---------- 形状与元素总数 ----------
    auto inputShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= inputShape->GetStorageShape().GetDim(i);
    }

    // ---------- 平台信息 ----------
    auto platformInfo = platform_ascendc::PlatformInfoManager::GetInstance().GetPlatformInfo(
        context->GetPlatformInfo());
    uint32_t coreNum = platformInfo.soc_version ==
        platform_ascendc::SocVersion::ASCEND910B ? 50 : CORE_NUM_MAX;

    // ---------- 核内分块 ----------
    uint32_t tileLength = (totalLength / coreNum) > totalLength
        ? totalLength : totalLength / coreNum;
    tileLength = tileLength < 1 ? 1 : tileLength;
    tileLength = ((tileLength + ALIGN_NUM - 1) / ALIGN_NUM) * ALIGN_NUM;

    uint32_t blockLength = (totalLength + tileLength - 1) / tileLength * tileLength;
    if (blockLength < tileLength) {
        blockLength = tileLength;
    }

    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(tileLength);
    tiling.set_blockLength(blockLength);
    tiling.set_coreNum(coreNum);

    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
        this->Input("x")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat()
            .Param();
        this->Output("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat()
            .Param();
        this->Attr("N").AttrType(REQUIRED);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("Ascend910");
        this->AICore().AddConfig("Ascend910b");
        this->AICore().AddConfig("Ascend310p");
    }
};

OP_ADD(Relu);

} // namespace ops
