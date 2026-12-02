/**
 * gcd123 算子 Host 侧实现
 *
 * 功能：计算 self 与 other 的最大公约数（Greatest Common Divisor, GCD）。
 * 输入：self(float16, ND, 4 维 [N4, N3, N2, N1])、other(float16, ND, 4 维，与 self 满足 Broadcast 关系)
 * 输出：out(float16, ND)，Shape 为 self 与 other Broadcast 后的 Shape
 *
 * 计算语义（float16 中保存的均为非负整数）：
 *   out[i] = gcd(self[i_bcast], other[i_bcast])
 */
#include <algorithm>
#include <vector>

#include "register/op_def_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

#include "op_host/gcd123_tiling.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t kExpectedDimNum = 4;   // 本算子约定 4 维 Shape
constexpr size_t kInputSelf = 0;        // 输入 self 索引
constexpr size_t kInputOther = 1;       // 输入 other 索引
constexpr size_t kOutputOut = 0;        // 输出 out 索引

// 将输入 Shape 右对齐扩展为 4 维（高位补 1），便于统一处理广播
void AlignTo4D(const gert::Shape &shape, uint32_t dims[4])
{
    std::fill(dims, dims + 4, 1);
    const size_t dimNum = shape.GetDimNum();
    OP_CHECK_IF(dimNum > kExpectedDimNum,
        OP_LOGE("gcd123", "shape dim num %zu exceeds %zu", dimNum, kExpectedDimNum),
        return);
    for (size_t i = 0; i < dimNum; ++i) {
        dims[4 - dimNum + i] = static_cast<uint32_t>(shape.GetDim(i));
    }
}

// 计算第 idx 维的行偏移步长（按元素计）；该维为 1 时步长为 0（广播）
uint64_t ComputeStride(const uint32_t dims[4], size_t idx)
{
    if (dims[idx] == 1) {
        return 0;
    }
    uint64_t stride = 1;
    for (size_t i = idx + 1; i < 4; ++i) {
        stride *= dims[i];
    }
    return stride;
}

} // namespace

/**
 * Shape 推导：out 的 Shape 为 self 与 other 逐维 Broadcast 后的结果
 */
static ge::graphStatus Gcd123InferShape(gert::InferShapeContext *context)
{
    OP_LOGD("gcd123", "Begin to infer shape.");
    const gert::Shape *selfShape = context->GetInputShape(kInputSelf);
    const gert::Shape *otherShape = context->GetInputShape(kInputOther);
    gert::Shape *outShape = context->GetOutputShape(kOutputOut);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    const size_t dimNum = std::max(selfShape->GetDimNum(), otherShape->GetDimNum());
    OP_CHECK_IF(dimNum > kExpectedDimNum,
        OP_LOGE("gcd123", "input dim num %zu exceeds %zu", dimNum, kExpectedDimNum),
        return ge::GRAPH_FAILED);

    outShape->SetDimNum(dimNum);
    for (size_t i = 0; i < dimNum; ++i) {
        const int64_t selfDim = selfShape->GetDimNum() >= dimNum - i ?
            selfShape->GetDim(selfShape->GetDimNum() - dimNum + i) : 1;
        const int64_t otherDim = otherShape->GetDimNum() >= dimNum - i ?
            otherShape->GetDim(otherShape->GetDimNum() - dimNum + i) : 1;
        OP_CHECK_IF(selfDim != otherDim && selfDim != 1 && otherDim != 1,
            OP_LOGE("gcd123", "dim %zu cannot broadcast: self=%lld, other=%lld",
                i, static_cast<long long>(selfDim), static_cast<long long>(otherDim)),
            return ge::GRAPH_FAILED);
        outShape->SetDim(i, std::max(selfDim, otherDim));
    }
    OP_LOGD("gcd123", "End to infer shape.");
    return ge::GRAPH_SUCCESS;
}

/**
 * 数据类型推导：输入输出均为 float16
 */
static ge::graphStatus Gcd123InferDataType(gert::InferDataTypeContext *context)
{
    context->SetInputDataType(kInputSelf, ge::DT_FLOAT16);
    context->SetInputDataType(kInputOther, ge::DT_FLOAT16);
    context->SetOutputDataType(kOutputOut, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

/**
 * Tiling 计算：
 *  - 将输出按“行”（每行 n1 个元素）分到各 AI Vector Core；
 *  - 下发输出 Shape、输入 Shape 与行偏移步长，供 Kernel 做广播索引。
 */
static ge::graphStatus Gcd123TilingFunc(gert::TilingContext *context)
{
    OP_LOGD("gcd123", "Begin to do gcd123 tiling.");

    Gcd123TilingData tilingData;

    uint32_t outDims[4];
    uint32_t selfDims[4];
    uint32_t otherDims[4];
    AlignTo4D(*context->GetOutputShape(kOutputOut), outDims);
    AlignTo4D(*context->GetInputShape(kInputSelf), selfDims);
    AlignTo4D(*context->GetInputShape(kInputOther), otherDims);

    const uint64_t totalNum = static_cast<uint64_t>(outDims[0]) * outDims[1] *
                              static_cast<uint64_t>(outDims[2]) * outDims[3];
    const uint64_t rows = static_cast<uint64_t>(outDims[0]) * outDims[1] *
                          static_cast<uint64_t>(outDims[2]);

    auto platformInfo = platform_ascendc::PlatformAscendCManager::GetInstance();
    const uint32_t aivCoreNum = platformInfo->GetCoreNumAiv();
    const uint32_t blockDim = std::max<uint32_t>(
        1U, std::min<uint32_t>(aivCoreNum, static_cast<uint32_t>(rows)));

    tilingData.set_blockDim(blockDim);
    tilingData.set_totalNum(static_cast<uint32_t>(totalNum));
    tilingData.set_rows(static_cast<uint32_t>(rows));
    tilingData.set_n4(outDims[0]);
    tilingData.set_n3(outDims[1]);
    tilingData.set_n2(outDims[2]);
    tilingData.set_n1(outDims[3]);
    tilingData.set_selfN4(selfDims[0]);
    tilingData.set_selfN3(selfDims[1]);
    tilingData.set_selfN2(selfDims[2]);
    tilingData.set_selfN1(selfDims[3]);
    tilingData.set_otherN4(otherDims[0]);
    tilingData.set_otherN3(otherDims[1]);
    tilingData.set_otherN2(otherDims[2]);
    tilingData.set_otherN1(otherDims[3]);
    tilingData.set_selfStride4(ComputeStride(selfDims, 0));
    tilingData.set_selfStride3(ComputeStride(selfDims, 1));
    tilingData.set_selfStride2(ComputeStride(selfDims, 2));
    tilingData.set_otherStride4(ComputeStride(otherDims, 0));
    tilingData.set_otherStride3(ComputeStride(otherDims, 1));
    tilingData.set_otherStride2(ComputeStride(otherDims, 2));

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0);

    Gcd123TilingData *tilingPtr = context->GetTilingData<Gcd123TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingPtr);
    *tilingPtr = tilingData;

    size_t *workspaces = context->MutableWorkspaceSizes();
    if (workspaces != nullptr) {
        workspaces[0] = 0;
    }

    OP_LOGD("gcd123", "End to do gcd123 tiling. blockDim=%u, totalNum=%llu",
        blockDim, static_cast<unsigned long long>(totalNum));
    return ge::GRAPH_SUCCESS;
}

} // namespace ops

namespace ge {
static ge::graphStatus SetGcd123TilingData(gert::TilingContext *context)
{
    return ops::Gcd123TilingFunc(context);
}
} // namespace ge

namespace ops {
IMPL_OP(Gcd123)
    .InferShape(Gcd123InferShape)
    .InferDataType(Gcd123InferDataType)
    .Tiling(ge::SetGcd123TilingData);
} // namespace ops
