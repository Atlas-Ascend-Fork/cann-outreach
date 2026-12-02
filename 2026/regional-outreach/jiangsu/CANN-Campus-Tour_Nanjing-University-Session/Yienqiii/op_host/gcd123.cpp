/**
 * \file gcd123.cpp
 * \brief Gcd123 算子 Host 侧实现：原型注册、shape 推导（Broadcast）、Tiling
 */

#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "gcd123_tiling.h"

namespace optiling {

constexpr uint32_t MAX_BLOCK_DIM = 8;   // 最多使用的 AI Core 核数

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape->GetDimensions() != 4 || otherShape->GetDimensions() != 4 || outShape->GetDimensions() != 4) {
        return ge::GRAPH_FAILED;
    }
    gert::DimVector sd = selfShape->GetDims();
    gert::DimVector od = otherShape->GetDims();
    gert::DimVector nd = outShape->GetDims();

    // 校验：维度值必须为静态正值，且各输入维度必须为 1 或与输出相等
    int64_t outLen = 1;
    for (int32_t d = 0; d < 4; ++d) {
        if (nd[d] <= 0 || sd[d] <= 0 || od[d] <= 0) {
            return ge::GRAPH_FAILED;   // 不支持动态 shape
        }
        if (sd[d] != 1 && sd[d] != nd[d]) {
            return ge::GRAPH_FAILED;
        }
        if (od[d] != 1 && od[d] != nd[d]) {
            return ge::GRAPH_FAILED;
        }
        outLen *= nd[d];
    }
    if (outLen > 0x7FFFFFFF) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tiling;
    tiling.set_outLen((uint32_t)outLen);
    tiling.set_selfLen((uint32_t)(sd[0] * sd[1] * sd[2] * sd[3]));
    tiling.set_otherLen((uint32_t)(od[0] * od[1] * od[2] * od[3]));
    tiling.set_n1((uint32_t)nd[3]);
    tiling.set_n2((uint32_t)nd[2]);
    tiling.set_n3((uint32_t)nd[1]);
    tiling.set_n4((uint32_t)nd[0]);

    // 广播步长：size 为 1 的维度步长为 0（该维度上取值不推进）
    tiling.set_sStride0((sd[0] > 1) ? (uint32_t)(sd[1] * sd[2] * sd[3]) : 0U);
    tiling.set_sStride1((sd[1] > 1) ? (uint32_t)(sd[2] * sd[3]) : 0U);
    tiling.set_sStride2((sd[2] > 1) ? (uint32_t)sd[3] : 0U);
    tiling.set_sStride3((sd[3] > 1) ? 1U : 0U);
    tiling.set_oStride0((od[0] > 1) ? (uint32_t)(od[1] * od[2] * od[3]) : 0U);
    tiling.set_oStride1((od[1] > 1) ? (uint32_t)(od[2] * od[3]) : 0U);
    tiling.set_oStride2((od[2] > 1) ? (uint32_t)od[3] : 0U);
    tiling.set_oStride3((od[3] > 1) ? 1U : 0U);

    uint32_t rows = (uint32_t)(nd[0] * nd[1] * nd[2]);
    context->SetBlockDim((rows < MAX_BLOCK_DIM) ? rows : MAX_BLOCK_DIM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// Broadcast shape 推导：out[d] = max(self[d], other[d])，要求两者满足 Broadcast 关系
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape->GetDimensions() != 4 || otherShape->GetDimensions() != 4) {
        return ge::GRAPH_FAILED;
    }
    gert::DimVector sd = selfShape->GetDims();
    gert::DimVector od = otherShape->GetDims();
    gert::DimVector nd(4);
    for (int32_t d = 0; d < 4; ++d) {
        if (sd[d] == od[d]) {
            nd[d] = sd[d];
        } else if (sd[d] == 1) {
            nd[d] = od[d];
        } else if (od[d] == 1) {
            nd[d] = sd[d];
        } else {
            return ge::GRAPH_FAILED;   // 不满足 Broadcast 关系
        }
    }
    *outShape = gert::Shape(nd);
    return ge::GRAPH_SUCCESS;
}

// 输出数据类型与输入一致（仅支持 float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    aclDataType selfType = context->GetInputDataType(0);
    aclDataType otherType = context->GetInputDataType(1);
    if (selfType != ge::DT_FLOAT16 || otherType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        // 算子支持的 AI 处理器型号，请替换为实际型号（npu-smi info 查询，如 ascend910b / 310p 等）
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);

} // namespace ops
