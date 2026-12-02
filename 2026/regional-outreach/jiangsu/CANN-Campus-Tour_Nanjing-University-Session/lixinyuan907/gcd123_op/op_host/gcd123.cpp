/**
 * @file gcd123.cpp
 * @brief gcd123（Gcd，最大公约数）算子 Host 侧实现，包含三部分：
 *        1. 算子原型注册：输入 self / other，输出 out，数据类型 float16，数据格式 ND
 *        2. Shape 与数据类型推导：按 Broadcast 规则推导 out 的 Shape
 *        3. Tiling 实现：把广播后的输出 Shape、两个输入的广播步长、核间切分信息写入 TilingData
 *
 * Broadcast 规则（与 NumPy / ONNX 一致）：两个输入 Shape 右对齐后逐维比较，
 * 每一维必须满足 selfDim == otherDim，或者其中一方为 1；out 在该维取两者较大值。
 * 例：[2, 3, 4, 5] 与 [2, 1, 4, 1] -> [2, 3, 4, 5]。
 *
 * 整数语义：AscendC 没有取最大公约数的向量指令，本算子把 float16 元素四舍五入成非负整数，
 * 在标量单元上用辗转相除求 GCD，再转回 float16。因此输入应当是整数值，
 * 且 |x| <= 2048（float16 能精确表示的整数范围）。
 */
#include <cstdint>

#include "graph/ge_error_codes.h"
#include "graph/types.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "gcd123_tiling.h"

namespace {
constexpr uint32_t kDimNum = optiling::GCD123_MAX_DIM_NUM;

// 每个核至少处理的元素个数。元素很少时启动满核只会增加调度开销，因此按需缩减核数。
constexpr uint32_t kMinElementsPerCore = 64;

/**
 * @brief 把 Shape 右对齐补齐成 4 维（rank 不足时左侧补 1）
 * @param [in]  shape 待补齐的 Shape
 * @param [out] dims  长度固定为 kDimNum 的维度数组
 */
void PadShapeToDim4(const gert::Shape &shape, uint32_t (&dims)[kDimNum])
{
    for (uint32_t i = 0; i < kDimNum; ++i) {
        dims[i] = 1U;
    }
    const uint32_t rank = static_cast<uint32_t>(shape.GetDimNum());
    if (rank > kDimNum) {
        return;
    }
    for (uint32_t i = 0; i < rank; ++i) {
        dims[kDimNum - rank + i] = static_cast<uint32_t>(shape.GetDim(i));
    }
}

/**
 * @brief 广播合法性判定：输入某一维要么等于输出该维，要么为 1
 */
bool IsBroadcastDimValid(uint32_t inDim, uint32_t outDim)
{
    return (inDim == outDim) || (inDim == 1U);
}

/**
 * @brief 计算输入在广播语义下的元素步长（行主序）
 *        广播维（输入为 1、输出大于 1）的步长置 0，这样 4 维下标的加权和会自动回退到同一元素
 */
void CalcBroadcastStride(const uint32_t (&inDims)[kDimNum], uint32_t (&strides)[kDimNum])
{
    strides[kDimNum - 1] = 1U;
    for (int32_t i = static_cast<int32_t>(kDimNum) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * inDims[i + 1];
    }
    for (uint32_t i = 0; i < kDimNum; ++i) {
        if (inDims[i] == 1U) {
            strides[i] = 0U;
        }
    }
}

/**
 * @brief 计算 4 维 Shape 的元素总数
 */
uint32_t CalcElementCount(const uint32_t (&dims)[kDimNum])
{
    uint32_t count = 1U;
    for (uint32_t i = 0; i < kDimNum; ++i) {
        count *= dims[i];
    }
    return count;
}

/**
 * @brief 判断输入是否真的需要广播寻址
 */
bool NeedBroadcast(const uint32_t (&inDims)[kDimNum], const uint32_t (&outDims)[kDimNum])
{
    for (uint32_t i = 0; i < kDimNum; ++i) {
        if (inDims[i] != outDims[i]) {
            return true;
        }
    }
    return false;
}
} // namespace

namespace ge {
namespace {
/**
 * @brief 取右对齐之后的第 i 维（rank 不足时返回 1）
 */
int64_t GetAlignedDim(const gert::Shape &shape, size_t outRank, size_t i)
{
    const size_t rank = shape.GetDimNum();
    const size_t offset = outRank - rank;
    if (i < offset) {
        return 1;
    }
    return shape.GetDim(i - offset);
}
} // namespace

/**
 * @brief InferShape：按 Broadcast 规则推导输出 Shape，输出维度数取两个输入的最大值
 */
static ge::graphStatus InferShape4Gcd123(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if ((selfShape == nullptr) || (otherShape == nullptr) || (outShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    const size_t selfRank = selfShape->GetDimNum();
    const size_t otherRank = otherShape->GetDimNum();
    if ((selfRank > kDimNum) || (otherRank > kDimNum)) {
        return ge::GRAPH_FAILED; // 本算子只支持不超过 4 维的输入
    }

    const size_t outRank = (selfRank > otherRank) ? selfRank : otherRank;
    outShape->SetDimNum(outRank);
    for (size_t i = 0; i < outRank; ++i) {
        const int64_t selfDim = GetAlignedDim(*selfShape, outRank, i);
        const int64_t otherDim = GetAlignedDim(*otherShape, outRank, i);
        if ((selfDim < 0) || (otherDim < 0)) {
            // 动态 Shape 无法在推导阶段确定广播结果，按未知维透传
            outShape->SetDim(i, -1);
            continue;
        }
        if ((selfDim != otherDim) && (selfDim != 1) && (otherDim != 1)) {
            return ge::GRAPH_FAILED; // 两个 Shape 不满足 Broadcast 关系
        }
        outShape->SetDim(i, (selfDim > otherDim) ? selfDim : otherDim);
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief InferDataType：输出数据类型与输入保持一致（本算子仅支持 float16）
 */
static ge::graphStatus InferDataType4Gcd123(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType selfDtype = context->GetInputDataType(0);
    const ge::DataType otherDtype = context->GetInputDataType(1);
    if (selfDtype != otherDtype) {
        return ge::GRAPH_FAILED; // 两个输入的数据类型必须一致
    }
    if (selfDtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED; // 本算子仅支持 float16
    }
    return context->SetOutputDataType(0, selfDtype);
}
} // namespace ge

namespace optiling {
/**
 * @brief Tiling 实现
 *        1. 把 self / other / out 的 Shape 右对齐补齐成 4 维
 *        2. 校验 Broadcast 合法性，并按「广播维步长为 0」计算两个输入的寻址步长
 *        3. 按输出元素总数与 AIV 核数确定启动核数，填充 TilingData
 */
static ge::graphStatus TilingForGcd123(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *selfStorageShape = context->GetInputShape(0);
    const gert::StorageShape *otherStorageShape = context->GetInputShape(1);
    const gert::StorageShape *outStorageShape = context->GetOutputShape(0);
    if ((selfStorageShape == nullptr) || (otherStorageShape == nullptr) || (outStorageShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &selfShape = selfStorageShape->GetStorageShape();
    const gert::Shape &otherShape = otherStorageShape->GetStorageShape();
    const gert::Shape &outShape = outStorageShape->GetStorageShape();
    if ((selfShape.GetDimNum() > kDimNum) || (otherShape.GetDimNum() > kDimNum) ||
        (outShape.GetDimNum() > kDimNum)) {
        return ge::GRAPH_FAILED;
    }

    uint32_t selfDims[kDimNum] = {1U, 1U, 1U, 1U};
    uint32_t otherDims[kDimNum] = {1U, 1U, 1U, 1U};
    uint32_t outDims[kDimNum] = {1U, 1U, 1U, 1U};
    PadShapeToDim4(selfShape, selfDims);
    PadShapeToDim4(otherShape, otherDims);
    PadShapeToDim4(outShape, outDims);

    // 再次校验广播关系：Tiling 阶段不信任上层推导结果，避免越界访问
    for (uint32_t i = 0; i < kDimNum; ++i) {
        if ((!IsBroadcastDimValid(selfDims[i], outDims[i])) ||
            (!IsBroadcastDimValid(otherDims[i], outDims[i]))) {
            return ge::GRAPH_FAILED;
        }
    }

    uint32_t selfStrides[kDimNum] = {0U, 0U, 0U, 0U};
    uint32_t otherStrides[kDimNum] = {0U, 0U, 0U, 0U};
    CalcBroadcastStride(selfDims, selfStrides);
    CalcBroadcastStride(otherDims, otherStrides);

    const uint32_t totalLength = CalcElementCount(outDims);
    const uint32_t selfLength = CalcElementCount(selfDims);
    const uint32_t otherLength = CalcElementCount(otherDims);

    // 按 AIV 核数切分：Kernel 侧固定为 AIV-only 调度，因此使用 AIV 核数
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }
    uint32_t blockNum = coreNum;
    if (totalLength < (blockNum * kMinElementsPerCore)) {
        blockNum = (totalLength + kMinElementsPerCore - 1U) / kMinElementsPerCore;
    }
    if (blockNum == 0U) {
        blockNum = 1U;
    }
    if (blockNum > coreNum) {
        blockNum = coreNum;
    }

    // 标量实现不额外申请 workspace，只保留框架要求的系统 workspace
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    }

    gert::TilingData *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_usedBlockNum(blockNum);
    tiling.set_selfLength(selfLength);
    tiling.set_otherLength(otherLength);
    tiling.set_outDim0(outDims[0]);
    tiling.set_outDim1(outDims[1]);
    tiling.set_outDim2(outDims[2]);
    tiling.set_outDim3(outDims[3]);
    tiling.set_selfStride0(selfStrides[0]);
    tiling.set_selfStride1(selfStrides[1]);
    tiling.set_selfStride2(selfStrides[2]);
    tiling.set_selfStride3(selfStrides[3]);
    tiling.set_otherStride0(otherStrides[0]);
    tiling.set_otherStride1(otherStrides[1]);
    tiling.set_otherStride2(otherStrides[2]);
    tiling.set_otherStride3(otherStrides[3]);
    tiling.set_selfNeedBroadcast(NeedBroadcast(selfDims, outDims) ? 1U : 0U);
    tiling.set_otherNeedBroadcast(NeedBroadcast(otherDims, outDims) ? 1U : 0U);

    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    context->SetBlockDim(blockNum);
    context->SetTilingKey(1);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
/**
 * @brief 算子原型定义
 *        算子名称 gcd123，OpType 为 Gcd123（CANN 中算子原型统一使用大驼峰，Kernel 入口小写为 gcd123）。
 *        两个输入 self / other，一个输出 out，数据类型 float16，数据格式 ND。
 */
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

        this->SetInferShape(ge::InferShape4Gcd123).SetInferDataType(ge::InferDataType4Gcd123);

        // Kernel 侧只使用标量计算单元，按 AIV-only 方式调度
        this->AICore()
            .SetTiling(optiling::TilingForGcd123)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93");
    }
};

OP_ADD(Gcd123);
} // namespace ops
