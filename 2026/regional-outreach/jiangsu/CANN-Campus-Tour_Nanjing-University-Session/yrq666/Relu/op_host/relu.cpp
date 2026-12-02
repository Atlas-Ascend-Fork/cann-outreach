/*!
 * \file relu.cpp
 * \brief Relu 算子 Host 侧实现：算子原型注册、Shape 推导、数据类型推导、Tiling 实现。
 *
 * 算子原型：Relu(x) -> y，y = max(0, x)
 *   - 输入 x：必选，float16 (DT_FLOAT16)，ND 数据格式（支持 4D shape [N4, N3, N2, N1]）。
 *   - 输出 y：必选，float16 (DT_FLOAT16)，ND 数据格式，shape 与输入一致。
 *
 * 说明：本算子为逐元素运算，Tiling 以“总元素个数”为一维切分依据，
 * 因此对任意秩（含 4D）的 ND 张量均适用，4D 形状自然满足要求。
 */
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/relu_tiling.h"

namespace optiling {

constexpr uint32_t BUFFER_NUM = 2;           // 必须与 Kernel 侧一致
constexpr uint32_t TILE_NUM = 8;             // 默认每核数据分块个数
constexpr uint32_t NUM_BLOCKS_DEFAULT = 8;   // 默认启动核数（上限）

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 获取平台信息（AIV / Vector 核数）
    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int32_t coreNum = platform.GetCoreNumAiv();

    // 2. 获取输入总元素个数（shape 各维乘积，天然支持 4D [N4,N3,N2,N1]）
    const uint64_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 3. 确定启动核数：min(物理 AIV 核数, NUM_BLOCKS_DEFAULT, totalLength)，
    //    并保证能整除 totalLength，从而 blockLength 为整数
    uint32_t blockDim = (coreNum > 0) ? static_cast<uint32_t>(coreNum) : NUM_BLOCKS_DEFAULT;
    if (blockDim > NUM_BLOCKS_DEFAULT) {
        blockDim = NUM_BLOCKS_DEFAULT;
    }
    if (blockDim > totalLength) {
        blockDim = static_cast<uint32_t>(totalLength);
    }
    while ((blockDim > 1) && (totalLength % blockDim != 0)) {
        --blockDim;
    }
    // 本算子为纯 Vector 算子，设置启动的 SIMD(AIV) 核数
    context->SetSimdNumBlocks(blockDim);

    // 4. 计算每核长度，并选取能整除的 tileNum（<= TILE_NUM）
    const uint64_t blockLength = totalLength / blockDim;
    uint32_t tileNum = TILE_NUM;
    while ((tileNum > 1) && (blockLength % (static_cast<uint64_t>(tileNum) * BUFFER_NUM) != 0)) {
        --tileNum;
    }

    // 5. 填充 TilingData
    ReluTilingData *tiling = context->GetTilingData<ReluTilingData>();
    tiling->totalLength = static_cast<uint32_t>(totalLength);
    tiling->tileNum = tileNum;

    // 6. 设置 workspace（逐元素算子无额外 workspace 需求；如需 AscendC API 预留可叠加系统空间）
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {

// Shape 推导：Relu 输出 shape 等于输入 shape
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = *xShape;
    return GRAPH_SUCCESS;
}

// 数据类型推导：Relu 输出数据类型等于输入数据类型
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {

class Relu : public OpDef {
public:
    explicit Relu(const char *name) : OpDef(name)
    {
        // 输入 x：必选，float16，ND 格式
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 y：必选，float16，ND 格式
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 Shape 推导与数据类型推导
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数，并声明支持的 AI 处理器系列
        // 注意：AddConfig 中的系列名需替换为实际硬件，且与顶层 CMake 的 ASCEND_SOC_SERIES 保持一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascendxxx");
    }
};

// 注册算子
OP_ADD(Relu);
}  // namespace ops
