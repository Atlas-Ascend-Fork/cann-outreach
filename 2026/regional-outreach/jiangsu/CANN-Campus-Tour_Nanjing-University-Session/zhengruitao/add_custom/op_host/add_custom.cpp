/**
 * add_custom 算子 Host 侧实现
 * 包含：Tiling 实现、InferShape/InferDataType、算子原型注册
 *
 * 算子定义：z = x + y
 *   x, y: 2 维张量 [N2, N1]，float16，ND，形状相同
 *   z   : 与输入同形状、同类型的输出张量
 */
#include "add_custom_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
// 分块模型：SIMD_NUM_BLOCKS * TILE_NUM * BUFFER_NUM * TILE_LENGTH = 每批 16384 个元素
const uint32_t SIMD_NUM_BLOCKS = 8; // 每个 AI Core 使用的 SIMD 核数
const uint32_t TILE_NUM = 8;        // 每个核上总计算数据分块个数
const uint32_t BUFFER_NUM = 2;     // UB 双缓冲数（与 op_kernel/add_custom.cpp 一致）
const uint32_t TILE_LENGTH = 128;  // 单次搬运/计算分块长度（与 op_kernel/add_custom.cpp 一致）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();

    // 校验数据规模满足固定分块模型，避免 Kernel 侧整除/越界
    uint32_t unitSize = SIMD_NUM_BLOCKS * TILE_NUM * BUFFER_NUM * TILE_LENGTH;
    if (totalLength == 0 || (totalLength % unitSize) != 0) {
        OP_TILING_CHECK(true,
            CORE_OP_TILING_LOG_ERROR << "add_custom requires totalLength to be a non-zero"
            << " multiple of " << unitSize << ", but got " << totalLength,
            return ge::GRAPH_FAILED);
    }

    context->SetSimdNumBlocks(SIMD_NUM_BLOCKS);

    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    OP_TILING_CHECK(tiling == nullptr,
        CORE_OP_TILING_LOG_ERROR << "failed to get tiling data buffer",
        return ge::GRAPH_FAILED);
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// 输出 shape 等于输入 x 的 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型跟随输入 x
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AddCustom : public OpDef
{
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 第一个输入 x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 第二个输入 y
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 请替换为实际支持的 AI 处理器系列，与根 CMakeLists.txt 的 ASCEND_SOC_SERIES 保持一致
            .AddConfig("ascend910b");
    }
};
OP_ADD(add_custom);
} // namespace ops
