/**
 * @file    add_custom.cpp
 * @brief   add_custom 算子 Host 侧实现：Tiling 计算、Shape/DataType 推导、算子原型注册
 *
 * 本文件为 msopgen 生成骨架中的 op_host/add_custom.cpp 的完整实现版本。
 * 其中 TilingFunc 为用户实现部分（核心逻辑），
 * InferShape / InferDataType / 算子注册为框架样板代码。
 */
#include "../op_kernel/add_custom_tiling.h"

#include "register/op_def.h"
#include "register/op_def_registry.h"
#include "common/common.h"
#include "tiling/platform/platform.h"
#include "tiling/tiling_base.h"
#include "tiling/tiling_data.h"
#include "utils/ge_common_types.h"
#include "op_proto.h"

namespace optiling {
// 参与计算的 AI Core（SIMD block）数量
static const uint32_t NUM_BLOCKS = 8;

/**
 * @brief Tiling 实现：由 Host 侧在调度前执行，把 Kernel 运行所需参数写入 TilingData
 *
 * @param context Tiling 上下文，可获取输入 shape 等信息
 * @return ge::GRAPH_SUCCESS 成功，ge::GRAPH_FAILED 失败
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 获取输入 x 的 shape（x、y 同 shape）
    const ge::Shape *inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 算子限定为 2 维输入 [N2, N1]
    if (inShape->GetOriginShape().GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    // 总元素个数 = N2 * N1
    uint32_t totalLength = inShape->GetOriginShape().GetShapeSize();
    if (totalLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 设置参与计算的 AI Core 数量
    context->SetSimdNumBlocks(NUM_BLOCKS);

    // 获取 TilingData 并写入
    AddCustomTilingData *tiling = context->GetTilingData<AddCustomTilingData>();
    tiling->totalLength = totalLength;

    // 本算子不需要额外 workspace
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
/**
 * @brief Shape 推导：输出 z 的 shape 与输入 x 相同
 */
graphStatus InferShape(InferContext *const context)
{
    ge::Shape outShape;
    if (context->GetInputShape(0, &outShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputShape(0, &outShape);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：输出 z 的 dtype 与输入 x 相同
 */
graphStatus InferDataType(InferContext *const context)
{
    ge::DataType outDtype;
    if (context->GetInputDataType(0, &outDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, outDtype);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
// 算子原型注册：绑定 Shape 推导与 DataType 推导函数
REGISTER_OPERATOR(AddCustom, InferShape, InferDataType);

// 注册 TilingData 类型与 Tiling 函数
REGISTER_TILING_DATA_CLASS(AddCustom, AddCustomTilingData);
REGISTER_TILING_FUNCS({
    {
        "AddCustom_CPU_Tiling",
        optiling::TilingFunc
    }
});
}  // namespace ops
