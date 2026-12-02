// add_custom算子Host侧实现
// 包含：Tiling实现、Shape推导、算子原型注册
#include <cstddef>
#include <cstdint>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_base.h"

#include "add_custom_tiling.h"

namespace optiling {

constexpr uint32_t BLOCK_DIM = 8;  // 每个算子实例使用的AI Core数量
constexpr uint32_t TILE_NUM = 8;   // 每个核上总计算数据分块个数

// Tiling实现：根据算子的shape等信息确定数据切分相关参数
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    // 输入x的总数据量（所有维度大小之积）
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // 设置AI Core数量
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(TILE_NUM);
    // 将TilingData序列化保存到Tiling缓冲区
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    // 本算子不需要workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

// Shape推导：z的shape与输入x的shape相同
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // 输入x：必选，float16，ND
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入y：必选，float16，ND
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出z：必选，float16，ND
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 关联InferShape函数
        this->SetInferShape(ge::InferShape);
        // 关联Tiling函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的AI处理器型号，需与CMakeLists.txt中ASCEND_SOC_SERIES保持一致，
        // 请替换为实际支持的AI处理器型号（如ascend910b、ascend310p）
        this->AICore().AddConfig("ascend910b");
    }
};

// 结束算子注册
OP_ADD(AddCustom);
}  // namespace ops
