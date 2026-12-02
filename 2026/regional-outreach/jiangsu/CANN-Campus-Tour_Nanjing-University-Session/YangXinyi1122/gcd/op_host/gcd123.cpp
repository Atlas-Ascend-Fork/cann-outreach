/**
 * @file gcd123.cpp
 * @brief gcd123 算子 Host 侧实现
 *
 * 包含三部分（CANN 8.x op_def_registry 注册模式）：
 *   1. optiling::TilingFunc  —— Tiling 计算：broadcast shape 校验、TilingData 序列化、
 *                               设置 blockDim / workspace；
 *   2. ge::InferShape        —— 图侧 shape 推断：输出 shape = self 与 other 的 broadcast shape；
 *   3. ops::gcd123 (OpDef)   —— 算子原型注册：输入/输出名称、dtype(float16)、format(ND)、
 *                               绑定 InferShape / InferDataType / TilingFunc。
 */
#include <cstdint>
#include <cstddef>
#include "register/op_def_registry.h"
#include "gcd123_tiling.h"
#include "../gcd123_math.h"

namespace optiling
{

/* 执行核数：Kernel 内按 AscendC::GetBlockNum() 自动均分数据，可按芯片核数调大 */
static const uint32_t BLOCK_DIM = 1;
/* 本算子固定支持 4 维 shape [N4, N3, N2, N1] */
static const uint32_t RANK = 4;

/*
 * Tiling 入口：
 *  - 读取两个输入的 4 维 shape，校验 broadcast 关系；
 *  - 计算 broadcast 后的输出 shape 与总元素数（带 uint32 溢出保护）；
 *  - 序列化 TilingData 至 tiling buffer（Kernel 侧以原始 POD 布局读取）；
 *  - 设置 blockDim（执行核数）与 workspace（本算子不需要 workspace）。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tiling;
    tiling.set_outSize(0);
    tiling.set_outN1(0);
    tiling.set_outN2(0);
    tiling.set_outN3(0);
    tiling.set_outN4(0);
    tiling.set_selfN1(0);
    tiling.set_selfN2(0);
    tiling.set_selfN3(0);
    tiling.set_selfN4(0);
    tiling.set_otherN1(0);
    tiling.set_otherN2(0);
    tiling.set_otherN3(0);
    tiling.set_otherN4(0);

    /* 获取两个输入的 shape */
    const gert::Dim *selfDim = context->GetInputShape(0);
    const gert::Dim *otherDim = context->GetInputShape(1);
    if (selfDim == nullptr || otherDim == nullptr) {
        return ge::GRAPH_FAILED;
    }
    /* 注：CANN 9.x 中该接口更名为 GetStorageShape() */
    const gert::Shape &selfShape = selfDim->GetOriginShape();
    const gert::Shape &otherShape = otherDim->GetOriginShape();

    /* 本算子固定支持 4 维 */
    if (selfShape.GetDimNum() != RANK || otherShape.GetDimNum() != RANK) {
        return ge::GRAPH_FAILED;
    }

    /* 逐维 broadcast 校验与计算：shape 为 [N4, N3, N2, N1]，GetDim(0)=N4 ... GetDim(3)=N1 */
    uint32_t outN[RANK] = {0};
    uint32_t selfN[RANK] = {0};
    uint32_t otherN[RANK] = {0};
    for (uint32_t d = 0; d < RANK; ++d) {
        selfN[d] = static_cast<uint32_t>(selfShape.GetDim(d));
        otherN[d] = static_cast<uint32_t>(otherShape.GetDim(d));
        if (!Gcd123BroadcastDim(selfN[d], otherN[d], &outN[d])) {
            /* self 与 other 在第 d 维不满足 broadcast 关系 */
            return ge::GRAPH_FAILED;
        }
    }

    /* 输出总元素数（uint64 中间量防溢出） */
    uint64_t outSize64 = 1;
    for (uint32_t d = 0; d < RANK; ++d) {
        outSize64 *= outN[d];
        if (outSize64 > UINT32_MAX) {
            return ge::GRAPH_FAILED;
        }
    }

    /* 填充 TilingData（维度按 N1..N4 存储，N1 为最内维） */
    tiling.set_outSize(static_cast<uint32_t>(outSize64));
    tiling.set_outN4(outN[0]);
    tiling.set_outN3(outN[1]);
    tiling.set_outN2(outN[2]);
    tiling.set_outN1(outN[3]);
    tiling.set_selfN4(selfN[0]);
    tiling.set_selfN3(selfN[1]);
    tiling.set_selfN2(selfN[2]);
    tiling.set_selfN1(selfN[3]);
    tiling.set_otherN4(otherN[0]);
    tiling.set_otherN3(otherN[1]);
    tiling.set_otherN2(otherN[2]);
    tiling.set_otherN1(otherN[3]);

    /* 序列化并写入 tiling buffer（作为 Kernel 的 tiling 入参传入） */
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    /* 设置执行核数 */
    context->SetBlockDim(BLOCK_DIM);

    /* workspace：本算子不需要 */
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace != nullptr) {
        currentWorkspace[0] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

} /* namespace optiling */

namespace ge
{

/*
 * Shape 推断：输出 shape = self 与 other 的 4 维 broadcast shape
 * （每维相等或其一为 1，否则推断失败）
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }
    if (selfShape->GetDimNum() != 4 || otherShape->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }

    outShape->SetDimCount(4);
    for (uint32_t d = 0; d < 4; ++d) {
        const uint64_t a = selfShape->GetDim(d);
        const uint64_t b = otherShape->GetDim(d);
        uint64_t o = 0;
        if (a == b) {
            o = a;
        } else if (a == 1) {
            o = b;
        } else if (b == 1) {
            o = a;
        } else {
            return GRAPH_FAILED;
        }
        outShape->SetDim(d, o);
    }
    return GRAPH_SUCCESS;
}

/* 数据类型推断：输入受算子原型限制为 float16，输出为 float16 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

} /* namespace ge */

namespace ops
{

/*
 * 算子原型定义与注册
 *  - 输入 self / other：float16, ND
 *  - 输出 out         ：float16, ND
 *  - 绑定 shape/类型推断与 Tiling 函数
 */
class gcd123 : public OpDef
{
public:
    explicit gcd123(const char *name) : OpDef(name)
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

        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

OP_ADD(gcd123);

} /* namespace ops */
