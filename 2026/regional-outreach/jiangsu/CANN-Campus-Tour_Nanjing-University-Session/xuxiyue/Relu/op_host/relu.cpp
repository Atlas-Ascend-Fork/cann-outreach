/*!
 * \file relu.cpp
 * \brief Relu 算子 Host 侧实现：算子原型注册、形状推导、Tiling 实现
 *
 * 算子规格：
 *   - 输入 x：float16，ND 格式，4 维 [N4, N3, N2, N1]
 *   - 输出 y：float16，ND 格式，与 x 同形状
 *   - 计算：y = max(0, x)（逐元素）
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform_ascendc.h"
#include "../op_kernel/relu_tiling_data.h"

namespace ops {

/*!
 * \brief Relu 算子原型注册
 */
class Relu : public OpDef {
public:
    explicit Relu(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        // 目标芯片（A2 训练系列 910B）；请根据实际硬件修改
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(Relu);

/*!
 * \brief Relu 形状推导：输出 y 与输入 x 同形状
 */
class ReluInferShape : public InferShape {
public:
    explicit ReluInferShape(const char* name) : InferShape(name) {}
    ge::graphStatus InferShape(const ge::CompositeInferrerContext& context) override
    {
        auto inputShape = context.GetInputShape(0);
        OP_CHECK_NULL(context, inputShape);
        OP_CHECK_IF(context, inputShape->GetDimNum() != 4,
            OP_LOGE(context, "Relu input must be 4D shape [N4, N3, N2, N1]"),
            return ge::GRAPH_FAILED);
        auto outputShape = context.GetOutputDesc(0)->SetShape(inputShape->GetOriginShape());
        OP_CHECK_NULL(context, outputShape);
        return ge::GRAPH_SUCCESS;
    }
};
OP_ADD(ReluInferShape);

} // namespace ops

namespace optiling {

constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;  // 每个 AIV Core 至少处理约 1024 个元素
constexpr uint64_t UB_RESERVED_BYTES = 8 * 1024; // 预留 UB 空间，避免 UB 被完全分配
constexpr int64_t BLOCK_BYTES = 32;             // Ascend 数据搬运基本数据块大小 32B

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(context, coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(context, ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    // Relu 为逐元素算子，不需要额外 workspace
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief Relu Tiling 实现
 *
 * 切分策略：
 *   1. 多核切分：将 totalNum 个元素平均分给 usedCoreNum 个 AIV Core，
 *      每个 Core 处理 blockFactor = totalNum / usedCoreNum 个元素；
 *      要求 totalNum 可被 core 数整除、每核长度 32B 对齐，Kernel 无需处理余数。
 *   2. 核内切分：每核数据按 ubFactor 个元素一块搬入 UB，
 *      双缓冲（输入/输出各 2 块，共 4 块 tile）+ 预留 8KB，超出部分循环处理。
 */
static ge::graphStatus ReluTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    OP_CHECK_IF(context, GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(context, GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    ReluTilingData* tiling = context->GetTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    /*
     * 获取输入 4 维 shape [N4, N3, N2, N1]，各维相乘得到总元素数。
     * ND 格式下存储形状即逻辑形状。
     */
    const auto* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    const gert::Shape storageShape = inputShape->GetStorageShape();
    OP_CHECK_IF(context, storageShape.GetDimNum() != 4,
        OP_LOGE(context, "Relu only supports 4D input shape [N4, N3, N2, N1]"),
        return ge::GRAPH_FAILED);

    const int64_t totalNum = storageShape.GetShapeSize();
    OP_CHECK_IF(context, totalNum <= 0, OP_LOGE(context, "totalNum is invalid"), return ge::GRAPH_FAILED);

    /*
     * float16: 2 Byte，32B 数据块 -> 16 个元素对齐
     */
    constexpr int64_t typeSize = 2;
    const int64_t alignNum = BLOCK_BYTES / typeSize;

    /*
     * 多核切分。
     * 每个 AIV Core 目标处理至少约 1024 个元素，
     * 避免输入不大时启用过多 Core 带来的调度开销。
     */
    int64_t usedCoreNum = (totalNum + MIN_SPLIT_THRESHOLD - 1) / MIN_SPLIT_THRESHOLD;

    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    /*
     * 向下寻找满足条件的 core 数：
     * 1. totalNum 可被 core 数整除
     * 2. 每核长度 blockFactor 满足 32B 对齐
     * 这样 Kernel 不需要处理 core remainder。
     */
    while (usedCoreNum > 1) {
        if ((totalNum % usedCoreNum == 0) && ((totalNum / usedCoreNum) % alignNum == 0)) {
            break;
        }
        --usedCoreNum;
    }
    const int64_t blockFactor = totalNum / usedCoreNum;

    /*
     * UB 切分（核内切分）。
     * Kernel 中输入/输出队列均使用双缓冲，共 4 份 tile 空间；
     * 同时预留 8KB UB，避免把整个 UB 全部分配掉。
     */
    const uint64_t usableUb = (ubSize > UB_RESERVED_BYTES) ? (ubSize - UB_RESERVED_BYTES) : ubSize;

    int64_t maxUbFactor = static_cast<int64_t>(usableUb / (4ULL * static_cast<uint64_t>(typeSize)));

    // UB tile 保持 32B 对齐
    maxUbFactor = (maxUbFactor / alignNum) * alignNum;
    if (maxUbFactor < alignNum) {
        maxUbFactor = alignNum;
    }

    int64_t ubFactor = (blockFactor < maxUbFactor) ? blockFactor : maxUbFactor;
    ubFactor = (ubFactor / alignNum) * alignNum;
    if (ubFactor <= 0) {
        ubFactor = alignNum;
    }

    /*
     * 写入 TilingData。
     */
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    /*
     * 设置实际启动的 AIV Core 数。
     */
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReluCompileInfo {};

IMPL_OP_OPTILING(Relu)
    .Tiling(ReluTilingFunc)
    .TilingParse(TilingParseForRelu);

} // namespace optiling
