/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现。
 *
 * 包含三部分：
 *  - namespace optiling：TilingFunc，计算切分参数并写入 TilingData、
 *    设置启动核数（numBlocks）与 workspace。
 *  - namespace ge：InferShape / InferDataType，图模式下的输出推导
 *    （z 与输入 x 同 shape、同 dtype）。
 *  - namespace ops：算子原型定义（OpDef）与注册（OP_ADD）。
 *
 * 算子语义：z = x + y，逐元素加法。
 * 输入 x、y / 输出 z：2 维 [N2, N1]，float16，ND 格式。
 */
#include "../op_kernel/add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// =============================================================================
// 一、Host 侧 Tiling 实现
// =============================================================================
namespace optiling {

/// 主块（tile）大小：每次搬运/计算处理的元素数。
/// 128 个 half = 256 字节，满足搬运对齐；双缓冲下 x/y/z 三队列共占
/// UB：3 * 2 * 256B = 1536B，远小于 UB 容量。可按目标芯片向量宽度调整。
constexpr uint32_t TILE_LENGTH = 128;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 1. 读取输入 shape，计算总元素数
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t shapeSize = xShape->GetOriginShape().GetShapeSize();
    if (shapeSize == 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t totalLength = static_cast<uint32_t>(shapeSize);

    // 2. 获取平台核数，决定启动核数。
    //    本算子为纯向量算子，优先按 AIV（Vector）核数切分；
    //    个别平台无独立 AIV 概念时回退到 AIC 核数，再回退到 1。
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t blockNum = platform.GetCoreNumAiv();
    if (blockNum == 0) {
        blockNum = platform.GetCoreNumAic();
    }
    if (blockNum == 0) {
        blockNum = 1;
    }
    context->SetSimdNumBlocks(blockNum);

    // 3. 写入 TilingData（标准 C++ 结构体，直接填充字段）
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileLength = TILE_LENGTH;

    // 4. 本算子不需要额外 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// =============================================================================
// 二、图模式输出推导（InferShape / InferDataType）
// =============================================================================
namespace ge {

/// 输出 z 的 shape 与输入 x 相同（逐元素运算，shape 不变）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *zShape = context->GetOutputShape(0);
    if (xShape == nullptr || zShape == nullptr) {
        return GRAPH_FAILED;
    }
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

/// 输出 z 的 dtype 与输入 x 相同（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

// =============================================================================
// 三、算子原型定义与注册
// =============================================================================
namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入 x：2 维 [N2, N1]，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：与 x 同类型/格式
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：与 x 同类型/格式/shape
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 注册图模式推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 关联 Host 侧 Tiling 函数，并声明支持的 AI 处理器系列。
        // 注意：AddConfig 的字符串必须与构建时 CMake 变量
        // ASCEND_SOC_SERIES 保持一致（见顶层 CMakeLists.txt / build.sh）。
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(AddCustom);
}  // namespace ops
