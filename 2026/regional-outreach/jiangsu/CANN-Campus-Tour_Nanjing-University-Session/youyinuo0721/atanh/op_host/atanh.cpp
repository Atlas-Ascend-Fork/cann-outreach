#include "atanh_tiling.h"

#include <algorithm>

#include "common/utils/attr_utils.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace optiling;

namespace {

constexpr int64_t kDimNum = 4;          // [N4, N3, N2, N1]
constexpr int64_t kAlignLength = 128;   // 每核负载按 128 个元素对齐，提高访存效率
constexpr int64_t kTileLength = 8192;   // 单次循环搬运/计算的元素上限

// shape 推导：输入输出同形，均为 4 维 ND
graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *inShape = context->GetInputShape(0);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (inShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    *outShape = *inShape;
    return GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    AtanhTilingData tiling;

    // 输入必须是 4 维 ND
    const gert::Shape *inShape = context->GetInputShape(0);
    if (inShape == nullptr || inShape->GetDimNum() != kDimNum) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalLength = inShape->GetShapeSize();
    if (totalLength <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 获取 AI Core 数量，确定并行核数
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
    int64_t coreNum = static_cast<int64_t>(ascendcPlatform->GetCoreNumAic());
    if (coreNum <= 0) {
        coreNum = 1;
    }

    // 每核负载：向上取整并按 kAlignLength 对齐；再回算实际使用的核数
    int64_t blockDim = coreNum;
    int64_t perCoreNum = (totalLength + blockDim - 1) / blockDim;
    perCoreNum = (perCoreNum + kAlignLength - 1) / kAlignLength * kAlignLength;
    if (perCoreNum <= 0) {
        perCoreNum = kAlignLength;
    }
    blockDim = (totalLength + perCoreNum - 1) / perCoreNum;

    // 核内再按 tileLength 切分，最后一片可能不满
    int64_t tileNum = (perCoreNum + kTileLength - 1) / kTileLength;
    int64_t tileLength = kTileLength;
    int64_t lastTileLength = perCoreNum - (tileNum - 1) * kTileLength;

    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_perCoreNum(static_cast<uint32_t>(perCoreNum));
    tiling.set_tileNum(static_cast<uint32_t>(tileNum));
    tiling.set_tileLength(static_cast<uint32_t>(tileLength));
    tiling.set_lastTileLength(static_cast<uint32_t>(lastTileLength));

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetWorkspaceSize(0);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace optiling {
// 注册 tiling 函数，TilingKey 默认为 0
IMPL_OP(Atanh).Tiling(TilingFunc);
} // namespace optiling

namespace ops {

// 算子原型定义：一个输入 x，一个输出 y，float16，ND
class Atanh : public OpDef {
public:
    explicit Atanh(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->AICore().SetTiling("Atanh");
    }
};

OP_ADD(Atanh);

} // namespace ops
