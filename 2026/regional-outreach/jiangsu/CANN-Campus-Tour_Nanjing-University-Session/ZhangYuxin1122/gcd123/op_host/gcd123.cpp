/**
 * Gcd123 算子 Host 侧实现
 *
 * 本文件包含三部分：
 *  1. Host 侧 Tiling 实现（optiling::TilingFunc）
 *  2. 图模式 shape / dtype 推导（ge::InferShape / ge::InferDataType，仅入图时调用）
 *  3. 算子原型定义与注册（ops::Gcd123 + OP_ADD）
 *
 * 算子规格：
 *  - 输入 self / other：float16、ND 格式、4 维（[N4, N3, N2, N1]）
 *  - 输出 out：float16、ND 格式、4 维，Shape = Broadcast(self, other)
 *  - 功能：逐元素求最大公约数
 */
#include "register/op_def_registry.h"

#include "../op_kernel/gcd123_tiling.h"

namespace optiling {

// 参与计算的最大核数。可根据芯片实际 AI Core 数量调大
// （910B 系列有 20 个以上 AI Core，取 8 以保证可移植性与小数据量下的调度效率）。
const uint32_t GCD123_MAX_CORE_NUM = 8;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    const gert::Shape &selfShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherShape = context->GetInputShape(1)->GetOriginShape();

    // 按 Broadcast 规则计算输出形状：逐维取两者较大值（两维大小不等时其中一方必须为 1）
    uint32_t outShape[GCD123_SHAPE_DIM];
    uint64_t totalNum = 1;
    for (uint32_t d = 0; d < GCD123_SHAPE_DIM; d++) {
        int64_t sd = selfShape.GetDim(d);
        int64_t od = otherShape.GetDim(d);
        if (sd < 0 || od < 0) {
            // 当前仅支持静态 Shape
            return ge::GRAPH_FAILED;
        }
        if (sd != od && sd != 1 && od != 1) {
            // 不满足 Broadcast 关系
            return ge::GRAPH_FAILED;
        }
        outShape[d] = static_cast<uint32_t>((sd > od) ? sd : od);
        totalNum *= static_cast<uint64_t>(outShape[d]);
    }

    // 按元素均分数据到各核，最后一个核处理余数
    uint32_t coreNum = (totalNum < GCD123_MAX_CORE_NUM) ? static_cast<uint32_t>(totalNum) : GCD123_MAX_CORE_NUM;
    if (coreNum == 0) {
        coreNum = 1;
    }
    uint32_t blockDim = static_cast<uint32_t>((totalNum + coreNum - 1) / coreNum);

    // 设置算子启动的核数
    context->SetSimdNumBlocks(coreNum);

    // 写入 Tiling 数据
    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    tiling->totalNum = static_cast<uint32_t>(totalNum);
    tiling->blockDim = blockDim;
    tiling->coreNum = coreNum;
    for (uint32_t d = 0; d < GCD123_SHAPE_DIM; d++) {
        tiling->selfShape[d] = static_cast<uint32_t>(selfShape.GetDim(d));
        tiling->otherShape[d] = static_cast<uint32_t>(otherShape.GetDim(d));
        tiling->outShape[d] = outShape[d];
    }

    // 本算子不使用 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

// 图模式 Shape 推导：out shape = Broadcast(self, other)
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return GRAPH_FAILED;
    }

    // 本算子仅支持 4 维输入
    if (selfShape->GetDimCount() != GCD123_SHAPE_DIM || otherShape->GetDimCount() != GCD123_SHAPE_DIM) {
        return GRAPH_FAILED;
    }

    *outShape = *selfShape;
    for (uint32_t d = 0; d < GCD123_SHAPE_DIM; d++) {
        int64_t sd = selfShape->GetDim(d);
        int64_t od = otherShape->GetDim(d);
        if (sd >= 0 && od >= 0) {
            outShape->SetDim(d, (sd > od) ? sd : od);
        }
    }
    return GRAPH_SUCCESS;
}

// 图模式 DataType 推导：输出 dtype 跟随输入
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        // 两个输入：self、other
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 一个输出：out
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 注册图模式推导函数（仅入图场景调用；aclnn 单算子调用不依赖）
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);

        // 关联 Host 侧 Tiling 实现，并声明支持的 AI 处理器系列
        // 注意：此处取值必须与顶层 CMakeLists.txt 中 ASCEND_SOC_SERIES 一致
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 注册算子原型
OP_ADD(Gcd123);

} // namespace ops
