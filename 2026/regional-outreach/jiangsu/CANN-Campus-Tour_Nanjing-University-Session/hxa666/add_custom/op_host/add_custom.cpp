/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册 + Tiling 实现
 *
 * 算子功能：对两个输入张量 x、y 执行逐元素加法，z = x + y。
 * 输入/输出：x、y、z 均为 float16 类型、ND 格式的 2 维张量，如 [N2, N1]。
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

// 每个 AI Core 内 double buffer 的份数
constexpr uint32_t BUFFER_NUM = 2;
// 每个 AI Core 内最大的内层切分次数
constexpr uint32_t MAX_TILE_NUM = 8;

/**
 * @brief Tiling 函数：根据输入 shape 计算 TilingData，并写入 TilingContext
 */
static ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context)
{
    // 1. 从输入 x 的 shape 计算元素总数（ND 格式，逐维相乘）
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const size_t dimNum = xShape->GetStorageShape().GetDimNum();
    uint32_t totalLength = 1;
    for (size_t i = 0; i < dimNum; ++i) {
        totalLength *= static_cast<uint32_t>(xShape->GetStorageShape().GetDim(i));
    }

    // 2. 选择核内切分次数：取不超过 MAX_TILE_NUM 且能整除 blockLength 的最大值，
    //    保证 kernel 侧 tileLength = blockLength / tileNum 无余数，避免边界读写越界。
    //    本算子按单核（blockDim = 1）处理，blockLength 即 totalLength。
    uint32_t blockLength = totalLength;
    uint32_t tileNum = 1;
    for (uint32_t tn = MAX_TILE_NUM; tn >= 1; --tn) {
        if (blockLength % tn == 0) {
            tileNum = tn;
            break;
        }
    }

    // 3. 设置核维度并填充 TilingData
    context->SetBlockDim(1);

    AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {

/**
 * @brief 算子原型定义：注册输入 x、y 与输出 z（float16 / ND）
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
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

        this->AICore().SetTiling(optiling::AddCustomTilingFunc);
    }
};

// 注册算子 add_custom
OP_ADD(AddCustom);
} // namespace ops
