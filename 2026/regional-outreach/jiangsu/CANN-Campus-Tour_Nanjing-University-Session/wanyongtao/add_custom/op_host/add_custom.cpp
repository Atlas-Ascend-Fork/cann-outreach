#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
// Tiling 策略常量：与核函数（Kernel）侧 add_custom.cpp 的 MAX_TILE_LENGTH 保持一致
const uint32_t NUM_BLOCKS = 8;        // 启动的核函数（Kernel）Block 数
const uint32_t TILE_NUM = 8;          // 每个 Block 内部分块数
const uint32_t MAX_TILE_LENGTH = 4096; // 单次搬运/计算的最大元素数（UB 预算内）

// 数据搬运基本粒度为 DataBlock（32 字节），float16 下 16 个元素即 32 字节，
// tileLength 按 16 元素向上对齐，保证非尾块搬运/计算满足对齐约束；
// 尾块由 Kernel 侧使用 DataCopyPad 非对齐搬运处理。
const uint32_t ALIGN_NUM = 16;

static inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输入 x、y、输出 z 同 shape（2 维 [N2, N1]，ND），按一维总元素数切分
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t perBlockLength = CeilDiv(totalLength, NUM_BLOCKS); // 每个 Block 处理的元素数
    uint32_t tileLength = CeilDiv(CeilDiv(perBlockLength, TILE_NUM), ALIGN_NUM) * ALIGN_NUM;
    if (tileLength > MAX_TILE_LENGTH) {
        // 超出 Kernel 侧 UB 分配上限（受支持的元素总数上限为 NUM_BLOCKS * TILE_NUM * MAX_TILE_LENGTH）
        return ge::GRAPH_FAILED;
    }

    context->SetSimdNumBlocks(NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->perBlockLength = perBlockLength;
    tiling->tileNum = TILE_NUM;
    tiling->tileLength = tileLength;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context)
{
    // z = x + y：z 与 x 同 shape（2 维 [N2, N1]）
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // z 与 x 同 dtype（float16）
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b"); // 需与 CMakeLists.txt 中 ASCEND_SOC_SERIES 保持一致
    }
};
OP_ADD(AddCustom);
} // namespace ops
