/**
 * add_custom 的 Host 侧实现：算子注册、shape 推导、dtype 推导与 tiling 计算。
 *
 * 算子原型：
 *   z = add_custom(x, y)
 *   x, y, z: float16, ND 格式, 2 维 shape [N2, N1]
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

namespace ops {

class AddCustom : public OpDef {
 public:
    explicit AddCustom(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetTiling(GetTiling);
        this->AICore()
            .SetTiling("add_custom_tiling")
            .SetFlag("enable_multicore", "true");
    }

    /**
     * Tiling 计算：根据输入 shape 与硬件信息计算切分策略。
     */
    static graph::Status GetTiling(const gert::TilingContext *context) {
        if (context == nullptr) {
            return GRAPH_FAILED;
        }

        // 输入 shape 校验：仅支持 2 维 [N2, N1]
        auto xShape = context->GetInputShape(0);
        if (xShape == nullptr) {
            return GRAPH_FAILED;
        }
        const uint32_t dimNum = xShape->GetStorageShape().GetDimNum();
        if (dimNum != 2) {
            return GRAPH_FAILED;
        }

        const uint32_t totalLength =
            xShape->GetStorageShape().GetDim(0) * xShape->GetStorageShape().GetDim(1);

        // 每个分块长度对齐到 32 字节对齐的 float16 个数（16 个 fp16）
        const uint32_t ALIGN_NUM = 16;
        uint32_t coreNum = 32;
        auto ascendcPlatform = ascendc::GetAscendComputePlatform(context);
        if (ascendcPlatform.GetCoreNum() != 0) {
            coreNum = ascendcPlatform.GetCoreNum();
        }
        uint32_t blockLength = (totalLength / ALIGN_NUM + coreNum - 1) / coreNum * ALIGN_NUM;
        if (blockLength < ALIGN_NUM) {
            blockLength = ALIGN_NUM;
        }
        uint32_t tileNum = (totalLength + blockLength - 1) / blockLength;
        uint32_t tailLength = totalLength - (tileNum - 1) * blockLength;

        optiling::AddCustomTilingData tilingData;
        tilingData.totalLength = totalLength;
        tilingData.tileNum = tileNum;
        tilingData.blockLength = blockLength;
        tilingData.tailLength = tailLength;

        if (context->GetRawTilingDataSizeInBytes() < sizeof(optiling::AddCustomTilingData)) {
            return GRAPH_FAILED;
        }
        errno_t ret = memcpy_s(context->GetRawTilingDataPointer(),
                               context->GetRawTilingDataSizeInBytes(),
                               &tilingData,
                               sizeof(optiling::AddCustomTilingData));
        if (ret != EOK) {
            return GRAPH_FAILED;
        }

        context->SetBlockDim(coreNum);
        context->SetTilingKey(0);
        return GRAPH_SUCCESS;
    }
};

OP_ADD(AddCustom);

}  // namespace ops
