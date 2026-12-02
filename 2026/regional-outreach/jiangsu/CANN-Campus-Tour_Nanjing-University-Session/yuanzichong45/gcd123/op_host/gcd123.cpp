/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * @file gcd123.cpp
 *
 * @brief gcd123 算子 Host 侧实现:
 *        算子原型注册、输出 shape 推导 (Broadcast)、数据类型推导、Tiling 数据计算
 *
 * 算子定义: out = gcd123(self, other)
 *   - self, other: float16, 4 维 [N4, N3, N2, N1], ND 格式
 *   - 两个输入需满足 Broadcast 关系 (每一维相等, 或其中一维为 1)
 *   - out: self 与 other 广播后的 shape, float16, ND
 *
 * 数值语义: float16 输入按整数值解释, 取绝对值后截断为整数, 用欧几里得算法求最大公约数:
 *   out[i] = gcd(trunc(|self[i]|), trunc(|other[i]|))
 *   gcd(a, 0) = a, gcd(0, b) = b, gcd(0, 0) = 0
 */
#include "gcd123_tiling.h"

#include <vector>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

/**
 * @brief 计算两个 4 维 shape 广播后的输出 shape (与 InferShape 逻辑一致)
 * @param selfShape  self 的 4 维 shape
 * @param otherShape other 的 4 维 shape
 * @param outShape   输出 4 维 shape (广播结果)
 * @return true: 广播合法; false: 存在不可广播的维
 */
static bool BroadcastShape4D(const int64_t *selfShape, const int64_t *otherShape, int64_t *outShape)
{
    for (int32_t d = 0; d < 4; ++d) {
        if (selfShape[d] != otherShape[d] && selfShape[d] != 1 && otherShape[d] != 1) {
            return false;
        }
        outShape[d] = (selfShape[d] >= otherShape[d]) ? selfShape[d] : otherShape[d];
    }
    return true;
}

/**
 * @brief Tiling 函数, 由框架在 kernel 启动前调用
 *
 * 切分策略 (逐元素算子 + Broadcast):
 *   - 按输出张量 (广播后) 的总元素数 totalLength 切分;
 *   - 启动 min(设备核数, totalLength) 个 AI Core, 每个 AI Core 负责输出线性索引上的一段连续区间;
 *   - Kernel 侧根据两个输入的 shape 做 Broadcast 索引映射, 逐元素求 GCD。
 */
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    Gcd123TilingData tiling;

    const gert::Shape &selfOrigin = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape &otherOrigin = context->GetInputShape(1)->GetOriginShape();

    if (selfOrigin.GetDims() != 4 || otherOrigin.GetDims() != 4) {
        context->SetBlockDim(0);
        return ge::GRAPH_FAILED;
    }

    int64_t selfDims[4] = {0, 0, 0, 0};
    int64_t otherDims[4] = {0, 0, 0, 0};
    for (int32_t d = 0; d < 4; ++d) {
        selfDims[d] = selfOrigin.GetDim(d);
        otherDims[d] = otherOrigin.GetDim(d);
    }

    int64_t outDims[4] = {0, 0, 0, 0};
    if (!BroadcastShape4D(selfDims, otherDims, outDims)) {
        context->SetBlockDim(0);
        return ge::GRAPH_FAILED;
    }

    uint32_t totalLength = 1;
    for (int32_t d = 0; d < 4; ++d) {
        totalLength = totalLength * static_cast<uint32_t>(outDims[d]);
    }
    if (totalLength == 0) {
        context->SetBlockDim(0);
        return ge::GRAPH_FAILED;
    }

    // AI Core 数: 取设备核数与总元素数的较小值 (避免空核)
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint32_t coreNum = static_cast<uint32_t>(ascendcPlatform.GetCoreNum());
    if (coreNum == 0) {
        coreNum = 1;
    }
    coreNum = (coreNum < totalLength) ? coreNum : totalLength;

    // 每个 AI Core 的数据长度 (向上取整), 最后一个 Core 处理剩余部分
    const uint32_t numPerCore = (totalLength + coreNum - 1) / coreNum;
    const uint32_t tailNum = totalLength - numPerCore * (coreNum - 1);

    tiling.set_outDim0(static_cast<uint32_t>(outDims[0]));
    tiling.set_outDim1(static_cast<uint32_t>(outDims[1]));
    tiling.set_outDim2(static_cast<uint32_t>(outDims[2]));
    tiling.set_outDim3(static_cast<uint32_t>(outDims[3]));
    tiling.set_selfDim0(static_cast<uint32_t>(selfDims[0]));
    tiling.set_selfDim1(static_cast<uint32_t>(selfDims[1]));
    tiling.set_selfDim2(static_cast<uint32_t>(selfDims[2]));
    tiling.set_selfDim3(static_cast<uint32_t>(selfDims[3]));
    tiling.set_otherDim0(static_cast<uint32_t>(otherDims[0]));
    tiling.set_otherDim1(static_cast<uint32_t>(otherDims[1]));
    tiling.set_otherDim2(static_cast<uint32_t>(otherDims[2]));
    tiling.set_otherDim3(static_cast<uint32_t>(otherDims[3]));
    tiling.set_totalLength(totalLength);
    tiling.set_blockNum(coreNum);
    tiling.set_numPerCore(numPerCore);
    tiling.set_tailNum(tailNum);

    // 设置启动的 AI Core 数
    context->SetBlockDim(coreNum);

    // 序列化 Tiling 数据
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // 本算子不需要 workspace
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

/**
 * @brief shape 推导: out = Broadcast(self, other)
 */
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);

    if (selfShape->GetDims() != 4 || otherShape->GetDims() != 4) {
        return GRAPH_FAILED;
    }

    int64_t selfDims[4] = {0, 0, 0, 0};
    int64_t otherDims[4] = {0, 0, 0, 0};
    for (int32_t d = 0; d < 4; ++d) {
        selfDims[d] = selfShape->GetDim(d);
        otherDims[d] = otherShape->GetDim(d);
    }

    int64_t outDims[4] = {0, 0, 0, 0};
    if (!optiling::BroadcastShape4D(selfDims, otherDims, outDims)) {
        return GRAPH_FAILED;
    }

    std::vector<int64_t> outShapeVec(outDims, outDims + 4);
    *outShape = gert::Shape(outShapeVec);
    return GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导: 输出与输入数据类型一致 (float16)
 */
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

/**
 * @brief gcd123 算子原型定义
 */
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        // 输入 self: float16, ND
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输入 other: float16, ND
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        // 输出 out: float16, ND
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        // 关联 shape 推导与数据类型推导函数
        this->SetInferShape(ge::InferShape)
             .SetInferDataType(ge::InferDataType);

        // 关联 Tiling 函数, 并注册支持的 AI 处理器型号 (请按实际设备调整)
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};

// 注册算子
OP_ADD(Gcd123);

} // namespace ops
