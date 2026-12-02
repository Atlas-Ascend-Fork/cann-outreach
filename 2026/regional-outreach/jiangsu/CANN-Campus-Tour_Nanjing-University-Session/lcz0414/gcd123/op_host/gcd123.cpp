/**
 * @file gcd123.cpp
 *
 * Gcd123 算子 Host 侧实现，包含四部分：
 *   1. TilingFunc    —— 写入三个 4D shape 与总元素数，设置核数；
 *   2. InferShape    —— 图模式输出 shape 推导（标准 4D broadcast）；
 *   3. InferDataType —— 输出 dtype 推导（跟随输入）；
 *   4. class Gcd123  —— 算子原型定义（OpDef）与注册。
 *
 * 算子语义：
 *   out[i] = gcd( |round(self[i])| , |round(other[i])| )
 * 其中 self / other 沿 4 维 ND shape [N4, N3, N2, N1] 按 broadcast 逐元素对齐。
 */
#include <cstdint>

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace optiling {

// 参与计算的 AI Core 数量。
// Kernel 侧按该数量（GetBlockNum()/GetBlockIdx()）对输出做线性切分，
// 建议按目标芯片实际可用 AICore 数调整。
constexpr uint32_t BLOCK_DIM = 20;

// Host 侧 Tiling 函数：框架在核函数启动前调用
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tiling;

    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    const gert::Shape *outShape = context->GetOutputShape(0);

    // 总元素数 = 广播后的元素数（= out 的元素数）
    tiling.set_totalLength(outShape->GetShapeSize());

    // Kernel 需要三个 shape 完成 broadcast 索引映射
    tiling.set_selfN4(static_cast<uint32_t>(selfShape->GetDim(0)));
    tiling.set_selfN3(static_cast<uint32_t>(selfShape->GetDim(1)));
    tiling.set_selfN2(static_cast<uint32_t>(selfShape->GetDim(2)));
    tiling.set_selfN1(static_cast<uint32_t>(selfShape->GetDim(3)));
    tiling.set_otherN4(static_cast<uint32_t>(otherShape->GetDim(0)));
    tiling.set_otherN3(static_cast<uint32_t>(otherShape->GetDim(1)));
    tiling.set_otherN2(static_cast<uint32_t>(otherShape->GetDim(2)));
    tiling.set_otherN1(static_cast<uint32_t>(otherShape->GetDim(3)));
    tiling.set_outN4(static_cast<uint32_t>(outShape->GetDim(0)));
    tiling.set_outN3(static_cast<uint32_t>(outShape->GetDim(1)));
    tiling.set_outN2(static_cast<uint32_t>(outShape->GetDim(2)));
    tiling.set_outN1(static_cast<uint32_t>(outShape->GetDim(3)));

    // 序列化写入 tiling 缓冲区，供 Kernel 侧读取
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 设置核数
    context->SetBlockDim(BLOCK_DIM);

    // 本算子不使用系统 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

// 输出 shape 推导：标准 4D broadcast 规则
//   逐维：相等 -> 取该值；其一为 1 -> 取非 1 一方；否则推导失败
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    const int32_t numDims = 4;
    for (int32_t d = 0; d < numDims; ++d) {
        const int64_t sd = selfShape->GetDim(d);
        const int64_t od = otherShape->GetDim(d);
        int64_t bd = 0;
        if (sd == od) {
            bd = sd;
        } else if (sd == 1) {
            bd = od;
        } else if (od == 1) {
            bd = sd;
        } else {
            GELOGE(0, "Gcd123 InferShape failed: dim[%d]=%lld is not broadcastable with %lld.",
                   d, static_cast<long long>(sd), static_cast<long long>(od));
            return ge::GRAPH_FAILED;
        }
        outShape->SetDim(d, bd);
    }
    return ge::GRAPH_SUCCESS;
}

// 输出 dtype 推导：输出跟随输入（本算子仅支持 float16）
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

// 算子原型定义
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        // 输入 self：float16，ND
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 other：float16，ND
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 out：float16，ND
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 注册图模式下的 shape / dtype 推导函数
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        // 关联 Host 侧 Tiling 函数，并声明支持的 AI 处理器型号（按实际芯片调整）
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910")
            .AddConfig("ascend910b")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

// 完成算子注册
OP_ADD(Gcd123);

}  // namespace ops
