/*
 * Gcd123 算子 Host 侧实现
 *
 * 算子原型: Gcd123(self, other) -> out
 *   self  : [N4,N3,N2,N1] float16 ND
 *   other : [N4,N3,N2,N1] float16 ND (与 self 满足 broadcast 关系)
 *   out   : broadcast(self, other) float16 ND
 *
 * 本文件包含三部分:
 *   1. optiling::TilingFunc   - Tiling 实现(计算各核所需切分参数)
 *   2. ge::InferShape/InferDataType - shape/数据类型推导(含 broadcast 校验)
 *   3. ops::Gcd123            - 算子原型定义与注册
 */

#include "gcd123_tiling.h"
#include "register/op_def_registry.h"

constexpr int32_t GCD123_RANK = 4;            // 固定 4 维 shape
constexpr int32_t GCD123_CORE_NUM = 8;        // 参与计算的核数(可按硬件调整)
constexpr uint64_t GCD123_MAX_TOTAL = 2147483647ULL; // kernel 侧用 int32 下标, 限制总元素数

namespace optiling {
// Tiling 函数: 读取输入输出 shape, 填充 TilingData 并设置核数
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    Gcd123TilingData tiling;

    const gert::StorageShape* selfShape = context->GetInputShape(0);
    const gert::StorageShape* otherShape = context->GetInputShape(1);
    const gert::StorageShape* outShape = context->GetOutputShape(0);

    int32_t rank = outShape->GetStorageShape().GetDimNum();
    if (rank != GCD123_RANK || selfShape->GetStorageShape().GetDimNum() != GCD123_RANK ||
        otherShape->GetStorageShape().GetDimNum() != GCD123_RANK) {
        return ge::GRAPH_FAILED;
    }

    uint64_t outTotal = 1;
    for (int32_t i = 0; i < GCD123_RANK; i++) {
        int64_t s = selfShape->GetStorageShape().GetDim(i);
        int64_t o = otherShape->GetStorageShape().GetDim(i);
        int64_t d = outShape->GetStorageShape().GetDim(i);
        if (s <= 0 || o <= 0 || d <= 0) {
            return ge::GRAPH_FAILED;
        }
        // broadcast 合法性复查(InferShape 已校验, 此处防御)
        if (s != d && s != 1) {
            return ge::GRAPH_FAILED;
        }
        if (o != d && o != 1) {
            return ge::GRAPH_FAILED;
        }
        outTotal *= (uint64_t)d;
    }
    if (outTotal == 0 || outTotal > GCD123_MAX_TOTAL) {
        return ge::GRAPH_FAILED;
    }

    tiling.set_selfDim0((uint32_t)selfShape->GetStorageShape().GetDim(0));
    tiling.set_selfDim1((uint32_t)selfShape->GetStorageShape().GetDim(1));
    tiling.set_selfDim2((uint32_t)selfShape->GetStorageShape().GetDim(2));
    tiling.set_selfDim3((uint32_t)selfShape->GetStorageShape().GetDim(3));
    tiling.set_otherDim0((uint32_t)otherShape->GetStorageShape().GetDim(0));
    tiling.set_otherDim1((uint32_t)otherShape->GetStorageShape().GetDim(1));
    tiling.set_otherDim2((uint32_t)otherShape->GetStorageShape().GetDim(2));
    tiling.set_otherDim3((uint32_t)otherShape->GetStorageShape().GetDim(3));
    tiling.set_outDim0((uint32_t)outShape->GetStorageShape().GetDim(0));
    tiling.set_outDim1((uint32_t)outShape->GetStorageShape().GetDim(1));
    tiling.set_outDim2((uint32_t)outShape->GetStorageShape().GetDim(2));
    tiling.set_outDim3((uint32_t)outShape->GetStorageShape().GetDim(3));
    tiling.set_outTotal((uint32_t)outTotal);

    // 设置参与计算的核数
    context->SetBlockDim(GCD123_CORE_NUM);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// Shape 推导: out = broadcast(self, other), 仅支持 4 维
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    gert::Shape* outShape = context->GetOutputShape(0);

    int32_t rank = selfShape->GetDimNum();
    if (rank != GCD123_RANK || otherShape->GetDimNum() != GCD123_RANK) {
        return ge::GRAPH_FAILED;
    }

    int64_t dims[GCD123_RANK];
    for (int32_t i = 0; i < GCD123_RANK; i++) {
        int64_t s = selfShape->GetDim(i);
        int64_t o = otherShape->GetDim(i);
        if (s <= 0 || o <= 0) {
            return ge::GRAPH_FAILED;
        }
        if (s == o) {
            dims[i] = s;
        } else if (s == 1) {
            dims[i] = o;
        } else if (o == 1) {
            dims[i] = s;
        } else {
            // 同维既不相等又都不为 1, 不满足 broadcast 关系
            return ge::GRAPH_FAILED;
        }
    }

    outShape->SetDimNum(GCD123_RANK);
    for (int32_t i = 0; i < GCD123_RANK; i++) {
        outShape->SetDim(i, dims[i]);
    }
    return ge::GRAPH_SUCCESS;
}

// 数据类型推导: 输入输出均为 float16
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
// 算子原型定义与注册
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        // 目标芯片配置, 必须与 CMakePresets.json 中 ASCEND_SOC_SERIES 保持一致
        // 常见取值: ascend910b / ascend910_93 / ascend310p3 / ascend910c
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);
} // namespace ops
