#include "add_custom_tiling.h"

#include "graph/tensor.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_util.h"

using namespace ge;

namespace optiling {

// 核内切分: 根据UB容量与核数计算每个Core的处理量和循环次数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 2维shape [N2, N1], ND格式下连续存储, 总长度为两维乘积
    const gert::StorageShape *xShape = context->GetInputShape(0);
    int64_t totalLength = 1;
    for (int64_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalLength *= xShape->GetStorageShape().GetDim(i);
    }

    // float16: 每个元素2字节
    int64_t ubSize;
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t aivNum = platformInfo.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE("add_custom", "cannot get core num"), return ge::GRAPH_FAILED);
    ubSize = platformInfo.GetUbSize();

    int64_t blockDim = aivNum;
    if (totalLength < blockDim) {
        blockDim = totalLength;
    }

    KernelAddTilingData tilingData;
    tilingData.totalLength = static_cast<uint32_t>(totalLength);
    // 每个Core单次处理 tileLength 个元素, tileNum次循环完成blockLength
    int64_t blockLength = totalLength / blockDim;
    int64_t tileLength = ubSize / sizeof(uint16_t) / 2 / 8; // 预留双缓存与余量
    if (blockLength < tileLength) {
        tileLength = blockLength;
    }
    tilingData.tileNum = static_cast<uint32_t>(blockLength / tileLength);

    KernelAddTilingData *tilingPtr = context->GetTilingData<KernelAddTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingPtr);
    *tilingPtr = tilingData;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->AICore().SetTiling(optiling::TilingFunc);
    }
};

OP_ADD(AddCustom);

} // namespace ops
