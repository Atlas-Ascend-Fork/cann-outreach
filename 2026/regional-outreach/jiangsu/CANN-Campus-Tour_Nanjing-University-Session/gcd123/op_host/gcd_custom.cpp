/**
 * @file gcd_custom.cpp
 *
 * gcd123 算子 Host 侧实现
 * 功能：对两个输入张量 self、other 逐元素求最大公约数（GCD），输出 out
 *   - 输入输出均为 float16、ND 格式
 *   - self 与 other 满足 broadcast 关系，out 为广播后的 shape（4 维 [N4, N3, N2, N1]）
 * 内容：算子注册（OpDef）+ shape 推导（InferShape）+ Tiling 实现（含广播 stride 计算）
 */
#include "gcd_custom_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {

const uint32_t BLOCK_DIM = 8;  // 参与并行计算的 AI Core 个数

// 计算两个 shape 的广播结果，以及两个输入在 4 维广播语义下的元素步长
// 约定：不足 4 维的 shape 高维补 1（右对齐）；某维为 1 时该维步长记 0（广播维）
static void CalBroadcast(const gert::Shape *selfShape, const gert::Shape *otherShape,
    uint32_t outDim[], uint32_t selfStride[], uint32_t otherStride[])
{
    int64_t selfDim[4] = {1, 1, 1, 1};
    int64_t otherDim[4] = {1, 1, 1, 1};
    size_t selfDimNum = selfShape->GetDimNum();
    size_t otherDimNum = otherShape->GetDimNum();
    for (int32_t i = 3; i >= 0; i--) {
        int32_t j = i - (4 - static_cast<int32_t>(selfDimNum));  // 右对齐映射
        if (j >= 0) {
            selfDim[i] = selfShape->GetDim(j);
        }
        j = i - (4 - static_cast<int32_t>(otherDimNum));
        if (j >= 0) {
            otherDim[i] = otherShape->GetDim(j);
        }
    }
    uint64_t selfInner = 1;
    uint64_t otherInner = 1;
    for (int32_t i = 3; i >= 0; i--) {
        outDim[i] = static_cast<uint32_t>(selfDim[i] > otherDim[i] ? selfDim[i] : otherDim[i]);
        // 本维步长 = 本张量低维所有维度的元素个数（广播维记 0）
        selfStride[i] = selfDim[i] == 1 ? 0 : static_cast<uint32_t>(selfInner);
        otherStride[i] = otherDim[i] == 1 ? 0 : static_cast<uint32_t>(otherInner);
        selfInner *= selfDim[i];
        otherInner *= otherDim[i];
    }
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t outDim[4];
    uint32_t selfStride[4];
    uint32_t otherStride[4];
    CalBroadcast(context->GetInputShape(0), context->GetInputShape(1), outDim, selfStride, otherStride);

    // 输出按"行"划分：一行 = 最内维 outDim3 个连续元素，总行数 = outDim0*outDim1*outDim2
    uint64_t rowNum = static_cast<uint64_t>(outDim[0]) * outDim[1] * outDim[2];
    uint32_t rowsPerCore = static_cast<uint32_t>((rowNum + BLOCK_DIM - 1) / BLOCK_DIM);

    tiling.set_outDim0(outDim[0]);
    tiling.set_outDim1(outDim[1]);
    tiling.set_outDim2(outDim[2]);
    tiling.set_outDim3(outDim[3]);
    tiling.set_rowNum(static_cast<uint32_t>(rowNum));
    tiling.set_rowsPerCore(rowsPerCore);
    tiling.set_selfStride0(selfStride[0]);
    tiling.set_selfStride1(selfStride[1]);
    tiling.set_selfStride2(selfStride[2]);
    tiling.set_selfStride3(selfStride[3]);
    tiling.set_otherStride0(otherStride[0]);
    tiling.set_otherStride1(otherStride[1]);
    tiling.set_otherStride2(otherStride[2]);
    tiling.set_otherStride3(otherStride[3]);

    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
// shape 推导：out = broadcast(self, other)
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    size_t selfDimNum = selfShape->GetDimNum();
    size_t otherDimNum = otherShape->GetDimNum();
    size_t maxDimNum = selfDimNum > otherDimNum ? selfDimNum : otherDimNum;
    if (maxDimNum > 4) {  // 本算子按 4 维 [N4, N3, N2, N1] 设计
        return GRAPH_FAILED;
    }

    outShape->SetDimNum(maxDimNum);
    for (size_t i = 0; i < maxDimNum; i++) {
        int64_t a = 1;  // 缺失的高维按 1 处理（右对齐）
        int64_t b = 1;
        if (i >= maxDimNum - selfDimNum) {
            a = selfShape->GetDim(i - (maxDimNum - selfDimNum));
        }
        if (i >= maxDimNum - otherDimNum) {
            b = otherShape->GetDim(i - (maxDimNum - otherDimNum));
        }
        if (a != b && a != 1 && b != 1) {  // 不满足 broadcast 关系
            return GRAPH_FAILED;
        }
        outShape->SetDim(i, a > b ? a : b);
    }
    return GRAPH_SUCCESS;
}

// 数据类型推导：输出类型与输入一致（float16）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        // 输入 self：[N4, N3, N2, N1]，float16，ND
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 other：可与 self 广播的 shape，float16，ND
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 out：广播后的 shape，float16，ND
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        // 关联 Tiling 函数
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            // 注册算子支持的 AI 处理器型号，请按实际环境增删
            .AddConfig("ascend910b")
            .AddConfig("ascend910")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};
// 注册算子
OP_ADD(Gcd123);
} // namespace ops
