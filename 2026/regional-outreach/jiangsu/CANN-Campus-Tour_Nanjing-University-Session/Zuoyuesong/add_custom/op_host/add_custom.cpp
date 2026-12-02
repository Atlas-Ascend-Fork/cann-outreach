/**
 * add_custom.cpp
 *
 * AddCustom 算子 host 侧实现（op_host）：
 *   - TilingFunc：根据输入 shape 计算 Tiling 参数（并行切核 + 分块大小）
 *   - InferShape：输出 z 的 shape 等于输入 x 的 shape
 *   - 算子原型注册：输入 x、y（fp16/ND），输出 z（fp16/ND）
 */
#include <cstddef>
#include <cstdint>

#include "graph/ge_api.h"
#include "graph/ge_tensor.h"
#include "register/tilingdata_base.h"
#include "register/opdef/add_custom_def.h"
#include "tiling/tiling_base.h"
#include "tiling/platform_info.h"
#include "tiling/platform_ascendc.h"
#include "add_custom_tiling.h"

namespace optiling {
constexpr uint32_t MAX_CORE_NUM = 8;   // 最多使用的并行核数
constexpr uint32_t TILE_LENGTH = 128;  // 每个分块 128 个元素（half 下为 256 字节）

/**
 * Tiling 实现：获取输入 shape，设置并行核数与分块大小，并保存 TilingData
 * @param context  Tiling 上下文
 * @return         执行状态
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = static_cast<uint32_t>(context->GetInputTensor(0)->GetShapeSize());
    // 数据量较小时减少使用核数，避免空核；数据量为 0 时保底 1 核（kernel 侧有断言）
    uint32_t blockDim =
        (totalLength == 0) ? 1 : ((totalLength < MAX_CORE_NUM) ? totalLength : MAX_CORE_NUM);
    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_tileLength(TILE_LENGTH);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
/**
 * shape 推导：AddCustom 为逐元素算子，输出 z 的 shape 与输入 x 相同
 * @param op 算子对象
 * @return   执行状态
 */
static ge::graphStatus InferShape(const ge::Operator &op)
{
    auto xShape = op.Input(0).GetShape();
    auto zShape = op.Output(0).SetShape(xShape);
    return zShape.GetStatus();
}

/**
 * AddCustom 算子原型注册（入口函数）
 */
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        // AddCustom 算子的第一个输入
        this->Input("x")
            .ParamType(REQUIRED)    // 代表输入必选
            .DataType({ ge::DT_FLOAT16 })   // 输入支持的数据类型
            .Format({ ge::FORMAT_ND })      // 输入支持的数据格式
            .UnknownShapeFormat({ ge::FORMAT_ND });  // 未知Shape情况下的Format的默认值
        // AddCustom 算子的第二个输入
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND });
        // AddCustom 算子的输出
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ ge::DT_FLOAT16 })
            .Format({ ge::FORMAT_ND })
            .UnknownShapeFormat({ ge::FORMAT_ND });
        // 关联InferShape函数
        this->SetInferShape(InferShape);
        // 关联Tiling函数
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 注册算子支持的AI处理器型号，请替换为实际支持的AI处理器型号
        this->AICore().AddConfig("ascend910b3");
    }
};
// 结束算子注册
OP_ADD(AddCustom);
} // namespace ops
