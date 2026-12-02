/*
 * add_custom —— Host 侧实现
 *
 * 包含三部分：
 *   1. namespace optiling : TilingFunc —— 计算 TilingData 并设置 AI Core 数
 *   2. namespace ge       : InferShape / InferDataType —— Shape 与数据类型推导
 *   3. namespace ops      : AddCustom 算子原型注册（输入输出、格式、数据类型、Tiling 绑定、目标芯片）
 *
 * 算子规格：
 *   输入 x, y : float16, ND
 *   输出 z    : float16, ND, shape 与 x 相同
 *   无自定义属性（纯 z = x + y）
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

// 参与计算的 AI Core 数上限（保守值；可按目标芯片的 AI Core 总数调整以获得更高并行度）
constexpr uint32_t MAX_BLOCK_DIM = 8;
// 每个 Core 至少处理的元素数（float16 下 16 个元素 = 32Byte，与 Kernel 侧对齐粒度保持一致）
constexpr uint32_t MIN_ELEMS_PER_CORE = 16;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    AddCustomTilingData tiling;

    // 由输入 x 的 shape 计算元素总数（支持任意维度，规格场景为 2 维 [N2, N1]）
    const gert::StorageShape* xShape = context->GetInputShape(0);
    uint32_t totalLength = 1;
    for (int i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }
    if (totalLength == 0) {
        totalLength = 1;
    }

    // 决定 AI Core 数：不超过 MAX_BLOCK_DIM，且保证每个 Core 至少 MIN_ELEMS_PER_CORE 个元素
    uint32_t blockNum = MAX_BLOCK_DIM;
    uint32_t maxBySize = totalLength / MIN_ELEMS_PER_CORE;
    if (maxBySize > 0 && maxBySize < blockNum) {
        blockNum = maxBySize;
    }
    if (blockNum == 0) {
        blockNum = 1;
    }
    context->SetBlockDim(blockNum);

    // 写入 TilingData 并序列化
    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// 逐元素运算：输出 shape 与输入 x 相同
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    gert::Shape* zShape = context->GetOutputShape(0);
    *zShape = *xShape;
    return GRAPH_SUCCESS;
}

// 输出数据类型与输入相同（float16）
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // 输入 x：float16, ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 y：float16, ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 z：float16, ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        // 绑定 Host 侧 Tiling 函数
        this->AICore().SetTiling(optiling::TilingFunc);
        // 目标芯片：默认 kirinx90（与工程模板一致）。
        // 如需在其它芯片（如 910B/310P）上编译，请同步修改此处与
        // build.sh 中的 -DASCEND_COMPUTE_UNIT。
        this->AICore().AddConfig("kirinx90");
    }
};

// 注册算子
OP_ADD(AddCustom);

} // namespace ops
