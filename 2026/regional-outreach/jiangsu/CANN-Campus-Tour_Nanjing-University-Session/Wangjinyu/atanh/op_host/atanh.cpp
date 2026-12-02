#include "atanh_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"

namespace optiling {

const uint32_t BLOCK_DIM = 8;   // 使用的 AI Core 个数
const uint32_t TILE_NUM = 8;    // 每个 AI Core 内部循环搬运/计算次数

static ge::graphStatus AtanhTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 输入 shape 校验：GetInputShape 直接返回 4 维 StorageShape [N4, N3, N2, N1]
    const gert::StorageShape* inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        OP_LOGE("Atanh", "get input shape failed");
        return ge::GRAPH_FAILED;
    }
    if (inShape->GetStorageShape().GetDimNum() != 4) {
        OP_LOGE("Atanh", "input shape must be 4 dims [N4, N3, N2, N1], got %u dims",
                inShape->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }

    // 2. 输入 dtype / format 校验：float16 + ND
    const gert::StorageDesc* inDesc = context->GetInputDesc(0);
    if (inDesc == nullptr) {
        OP_LOGE("Atanh", "get input desc failed");
        return ge::GRAPH_FAILED;
    }
    if (inDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE("Atanh", "input dtype must be float16");
        return ge::GRAPH_FAILED;
    }
    if (inDesc->GetFormat() != ge::FORMAT_ND) {
        OP_LOGE("Atanh", "input format must be ND");
        return ge::GRAPH_FAILED;
    }

    // 3. 展开为总元素数（ND 格式逐元素处理，4 个维度相乘）
    uint32_t totalLength = 1;
    for (uint32_t i = 0; i < inShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= inShape->GetStorageShape().GetDim(i);
    }

    // 4. 数据切分约束：totalLength 必须能被 BLOCK_DIM * TILE_NUM 整除，
    //    保证各核均分、每核内各次循环长度一致（整数 64 的倍数）
    if (totalLength % BLOCK_DIM != 0 || (totalLength / BLOCK_DIM) % TILE_NUM != 0) {
        OP_LOGE("Atanh",
                "totalLength(%u) must be divisible by blockDim(%u) * tileNum(%u)",
                totalLength, BLOCK_DIM, TILE_NUM);
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(BLOCK_DIM);

    AtanhTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {

class AtanhOp : public OpDef {
public:
    explicit AtanhOp(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetTiling(optiling::AtanhTilingFunc);
        this->AICore().SetConfig("arch", "ascend910");
    }
};

OP_ADD(Atanh);

}  // namespace ops
