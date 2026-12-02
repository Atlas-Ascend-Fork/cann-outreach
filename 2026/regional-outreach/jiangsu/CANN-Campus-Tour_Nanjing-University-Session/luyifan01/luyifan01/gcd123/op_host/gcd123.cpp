#include "register/op_registry.h"
#include "op_host/gcd123_tiling.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_tools.h"
#include "log/log.h"

#include <vector>
#include <algorithm>

using namespace ge;

namespace ops {

/**
 * Gcd123 算子 Host 侧实现
 * 输入: self (FP16, ND, 4D), other (FP16, ND, 4D) — 满足 broadcast 关系
 * 输出: out  (FP16, ND, 4D) — broadcast 后的 shape
 */
class Gcd123 : public OpTask {
public:
    ge::graphStatus TilingFunc(gert::TilingContext *context) override
    {
        Gcd123TilingData tilingData;
        auto selfShape = context->GetInputShape(0);
        auto otherShape = context->GetInputShape(1);
        auto outShape = context->GetOutputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

        // 1. 计算 broadcast 后的输出 shape (4 维)
        std::vector<int64_t> selfDims(4), otherDims(4), outDims(4);
        const gert::Shape &sShape = selfShape->GetOriginShape();
        const gert::Shape &oShape = otherShape->GetOriginShape();
        if (sShape.GetDimNum() != 4 || oShape.GetDimNum() != 4) {
            OP_LOGE("Gcd123", "input dim num must be 4");
            return ge::GRAPH_FAILED;
        }
        for (int i = 0; i < 4; i++) {
            selfDims[i] = sShape.GetDim(i);
            otherDims[i] = oShape.GetDim(i);
        }
        for (int i = 0; i < 4; i++) {
            if (selfDims[i] == otherDims[i]) {
                outDims[i] = selfDims[i];
            } else if (selfDims[i] == 1) {
                outDims[i] = otherDims[i];
            } else if (otherDims[i] == 1) {
                outDims[i] = selfDims[i];
            } else {
                OP_LOGE("Gcd123",
                        "input shapes do not satisfy broadcast relation at dim %d", i);
                return ge::GRAPH_FAILED;
            }
        }

        // 2. 填充输出 shape
        gert::Shape outGShape;
        outGShape.SetDimNum(4);
        int64_t total = 1;
        for (int i = 0; i < 4; i++) {
            outGShape.SetDim(i, outDims[i]);
            total *= outDims[i];
            tilingData.outShape[i] = static_cast<uint32_t>(outDims[i]);
            tilingData.selfShape[i] = static_cast<uint32_t>(selfDims[i]);
            tilingData.otherShape[i] = static_cast<uint32_t>(otherDims[i]);
        }
        outShape->SetOriginShape(outGShape);
        outShape->SetShape(gert::Shape(outGShape));

        // 3. 计算 blockDim：不超过输出元素总数和核数上限
        auto platformInfo = context->GetPlatformInfo();
        uint32_t maxCoreNum = 1;
        if (platformInfo != nullptr) {
            maxCoreNum = static_cast<uint32_t>(platformInfo->GetCoreNumAiCore());
        }
        if (maxCoreNum == 0) {
            maxCoreNum = 1;
        }
        uint32_t totalNum = static_cast<uint32_t>(total);
        tilingData.totalNum = totalNum;
        tilingData.blockDim = std::min(maxCoreNum, totalNum == 0 ? 1 : totalNum);

        // 4. 写入 tiling data
        context->SetBlockDim(tilingData.blockDim);
        gert::TilingData *tiling = context->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        tiling->SetDataSize(sizeof(Gcd123TilingData));
        errno_t ret = memcpy_s(tiling->GetData(), tiling->GetCapacity(),
                               &tilingData, sizeof(Gcd123TilingData));
        if (ret != EOK) {
            OP_LOGE("Gcd123", "memcpy tiling data failed");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
};

// 注册算子实现
static ge::graphStatus TilingPrepareForGcd123(gert::TilingContext *context)
{
    Gcd123 tiling;
    return tiling.TilingFunc(context);
}

static ge::graphStatus InferShapeForGcd123(gert::InferShapeContext *context)
{
    auto selfShape = context->GetInputShape(0);
    auto otherShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const gert::Shape &sShape = selfShape->GetOriginShape();
    const gert::Shape &oShape = otherShape->GetOriginShape();
    if (sShape.GetDimNum() != 4 || oShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape outGShape;
    outGShape.SetDimNum(4);
    for (int i = 0; i < 4; i++) {
        int64_t sd = sShape.GetDim(i);
        int64_t od = oShape.GetDim(i);
        if (sd == od) {
            outGShape.SetDim(i, sd);
        } else if (sd == 1) {
            outGShape.SetDim(i, od);
        } else if (od == 1) {
            outGShape.SetDim(i, sd);
        } else {
            OP_LOGE("Gcd123", "shapes do not satisfy broadcast relation at dim %d", i);
            return ge::GRAPH_FAILED;
        }
    }
    outShape->SetOriginShape(outGShape);
    outShape->SetShape(gert::Shape(outGShape));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForGcd123(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(Gcd123)
    .InferShape(InferShapeForGcd123)
    .InferDataType(InferDataTypeForGcd123)
    .Tiling(TilingPrepareForGcd123);

} // namespace ops
