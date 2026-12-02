/*
 * atanh 算子 Host 侧实现：
 *  - 形状推导与类型/格式校验
 *  - Tiling 计算（数据量按核均分）
 *  - 算子注册
 */
#include <vector>

#include "common/common_header.h"
#include "common/log/log.h"
#include "register/op_def_registry.h"

#include "atanh_tiling.h"

using namespace ge;

namespace {

constexpr uint32_t INPUT_DIM_NUM = 4;  // 4 维：[N4, N3, N2, N1]

}  // namespace

namespace optiling {

static ge::graphStatus AtanhTilingFunc(gert::TilingContext *context)
{
    AtanhTilingData *tiling = context->GetTilingData<AtanhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape *inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_IF(inputShape->GetStorageShape().GetDimNum() != INPUT_DIM_NUM,
        OP_LOGE(context, "input dim num must be 4, but got %u.",
            static_cast<uint32_t>(inputShape->GetStorageShape().GetDimNum())),
        return ge::GRAPH_FAILED);

    int64_t totalLength = 1;
    for (size_t i = 0; i < static_cast<size_t>(INPUT_DIM_NUM); ++i) {
        int64_t dim = inputShape->GetStorageShape().GetDim(i);
        OP_CHECK_IF(dim <= 0, OP_LOGE(context, "dim %zu must be positive, but got %ld.", i, dim),
            return ge::GRAPH_FAILED);
        totalLength *= dim;
    }

    // float16 每元素 2 字节；按核数均分，尾部由最后一个核处理
    uint32_t coreNum = static_cast<uint32_t>(context->GetComputeNodeInfo().GetCoreNumAiv());
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint32_t tileLength = 8192;  // 每个核单次处理的元素个数
    if (totalLength < static_cast<int64_t>(coreNum)) {
        coreNum = 1;
    }
    uint32_t perCore = static_cast<uint32_t>(totalLength / coreNum);
    if (perCore < tileLength) {
        tileLength = perCore == 0 ? 1 : perCore;
    }

    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileLength = tileLength;
    tiling->blockNum = coreNum;
    tiling->tailLength = static_cast<uint32_t>(totalLength % coreNum);

    context->SetBlockDim(coreNum);
    tiling->SaveToBuffer();
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AtanhTilingParseFunc(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Atanh)
    .Tiling(AtanhTilingFunc)
    .TilingParse<AtanhTilingData>(AtanhTilingParseFunc);

}  // namespace optiling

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

        this->Attr("dtype").AttrType(OPTIONAL).Int(1);

        this->AICore()
            .SetTiling(optiling::AtanhTilingFunc)
            .SetFlag("OP_SUPPORT_STATIC_SHAPE");
    }
};

REGISTER_OP(Atanh, Atanh);

}  // namespace ops
