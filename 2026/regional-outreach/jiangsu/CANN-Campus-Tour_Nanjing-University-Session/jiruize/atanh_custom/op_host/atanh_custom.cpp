/**
 * @file atanh_custom.cpp
 * @brief atanh 自定义算子 Host 侧实现
 *
 * 包含：
 *  1. 算子原型定义（OpDef）与注册
 *  2. 图模式输出 shape / 数据类型推导
 *  3. Host 侧 Tiling 实现
 */

#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "atanh_tiling.h"
#include "atanh_tiling_defines.h"

namespace optiling {

/**
 * @brief atanh Host 侧 Tiling 函数
 *
 * 输入为 4 维 [N4, N3, N2, N1] 的 float16 ND 张量，
 * 将整个张量按元素总数 totalElements = N4 * N3 * N2 * N1 视为一维向量，
 * 切分为 blockNum 段连续数据（最后一段可能较短）分配给多个 AICore 并行计算。
 *
 * @param context Tiling 上下文
 * @return ge::GRAPH_SUCCESS 表示成功，否则返回错误码
 */
ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto *tiling = context->GetTilingData<AtanhTilingData>();

    const auto *inputShape = context->GetInputShape(0);
    const uint32_t totalElements = inputShape->GetStorageShape().GetShapeSize();

    uint32_t aicoreNum = AscendC::GetAICoreNum();
    if (aicoreNum == 0) {
        aicoreNum = 1;
    }

    // 数据量较小时单核完成；否则按阈值切分，且不超过可用核数
    uint32_t blockNum = 1;
    if (totalElements > ATANH_CUSTOM_SPLIT_THRESHOLD) {
        const uint32_t needBlock =
            (totalElements + ATANH_CUSTOM_SPLIT_THRESHOLD - 1) / ATANH_CUSTOM_SPLIT_THRESHOLD;
        blockNum = std::min(aicoreNum, needBlock);
    }
    const uint32_t numPerCore = (totalElements + blockNum - 1) / blockNum;
    const uint32_t tailNum = totalElements - numPerCore * (blockNum - 1);

    tiling->totalElements = totalElements;
    tiling->blockNum = blockNum;
    tiling->numPerCore = numPerCore;
    tiling->tailNum = tailNum;
    // Atanh 计算每核所需临时空间不超过其处理元素的字节数
    tiling->tmpBufferSize = numPerCore * ATANH_CUSTOM_DTYPE_SIZE;

    context->SetBlockDim(blockNum);

    // 本算子不需要额外 workspace
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    workspaceSizes[0] = 0;

    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * @brief 图模式输出 shape 推导：输出 shape 与输入一致
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *inputShape = context->GetInputShape(0);
    auto *outputShape = context->GetOutputShape(0);
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 图模式输出数据类型推导：输出类型与输入一致
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * @brief atanh 自定义算子原型定义
 *
 * atanh(x)：逐元素反双曲正切，y = 0.5 * ln((1 + x) / (1 - x))
 * 输入 x：float16，ND，4 维 [N4, N3, N2, N1]
 * 输出 y：float16，ND，与输入 shape 相同
 *
 * 注意：自定义算子 OpType 不能与内置算子重名，
 * 内置算子为 Atanh，故此处命名为 AtanhCustom，
 * 对应 kernel 入口函数名 / 实现文件名为 atanh_custom。
 */
class AtanhCustom : public OpDef {
public:
    explicit AtanhCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(AtanhCustom);

}  // namespace ops
