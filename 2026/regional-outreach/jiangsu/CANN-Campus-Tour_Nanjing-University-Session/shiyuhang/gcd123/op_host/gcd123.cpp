/**
 * @file gcd123.cpp
 * @brief gcd123 算子 Host 侧实现：算子注册、Shape 推导（Broadcast）、Tiling 切分
 */
#include "gcd123_tiling.h"

#include <algorithm>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

/**
 * Tiling 函数：
 * 1. 校验 self / other 均为 4 维且满足 Broadcast 关系；
 * 2. 计算输出 Shape 并将 4 维信息写入 TilingData；
 * 3. 按 AI Core 数量对输出总元素数做均匀切分。
 */
static ge::graphStatus Tiling4Gcd123(gert::TilingContext *context)
{
    const gert::StorageShape *selfShape = context->GetInputShape(0);
    const gert::StorageShape *otherShape = context->GetInputShape(1);
    if (selfShape == nullptr || otherShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &s = selfShape->GetStorageShape();
    const gert::Shape &o = otherShape->GetStorageShape();
    if (s.GetDimNum() != 4 || o.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tilingData;
    uint32_t totalNum = 1;
    for (size_t i = 0; i < 4; ++i) {
        uint32_t sd = static_cast<uint32_t>(s.GetDim(i));
        uint32_t od = static_cast<uint32_t>(o.GetDim(i));
        if (sd != od && sd != 1 && od != 1) {
            // 不满足 Broadcast 关系
            return ge::GRAPH_FAILED;
        }
        uint32_t bd = std::max(sd, od);
        tilingData.set_selfDim(i, sd);
        tilingData.set_otherDim(i, od);
        tilingData.set_outDim(i, bd);
        totalNum *= bd;
    }
    tilingData.set_totalNum(totalNum);

    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t blockDim = platformInfo.GetCoreNumAiv();
    blockDim = std::min(blockDim, totalNum);
    blockDim = std::max(blockDim, 1U);
    context->SetBlockDim(blockDim);

    tilingData.SaveToBuffer(context->GetRawTilingDataPointer(), context->GetRawTilingDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * Shape 推导：out 的 Shape 为 self 与 other 逐维 Broadcast 后的 4 维 Shape。
 */
static ge::graphStatus InferShape4Gcd123(gert::InferShapeContext *context)
{
    const gert::ShapeWrapper *selfWrapper = context->GetInputShape(0);
    const gert::ShapeWrapper *otherWrapper = context->GetInputShape(1);
    gert::ShapeWrapper *outWrapper = context->GetOutputShape(0);
    if (selfWrapper == nullptr || otherWrapper == nullptr || outWrapper == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &s = selfWrapper->GetStorageShape();
    const gert::Shape &o = otherWrapper->GetStorageShape();
    if (s.GetDimNum() != 4 || o.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape out;
    for (size_t i = 0; i < 4; ++i) {
        int64_t sd = s.GetDim(i);
        int64_t od = o.GetDim(i);
        if (sd != od && sd != 1 && od != 1) {
            return ge::GRAPH_FAILED;
        }
        out.SetDim(i, std::max(sd, od));
    }
    outWrapper->SetStorageShape(out);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Gcd123);
}  // namespace ops

namespace optiling {
IMPL_OP(Gcd123).InferShape(ge::InferShape4Gcd123).Tiling(Tiling4Gcd123);
}  // namespace optiling
