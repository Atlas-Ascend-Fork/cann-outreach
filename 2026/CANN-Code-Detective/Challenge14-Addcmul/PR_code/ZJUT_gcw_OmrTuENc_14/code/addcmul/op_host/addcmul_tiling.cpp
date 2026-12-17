/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 *
 * y = input + value * x1 * x2
 * 三输入同 shape，按第 0 个输入的 shape 计算总元素数，8 核切分，
 * 属性 value 经 tilingData 下发到 kernel 侧。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/addcmul_tiling_data.h"
#include "../op_kernel/addcmul_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_BLOCK_SIZE = 32;   // UB / GM 搬运的 32B 对齐粒度
constexpr int64_t BLOCK_DIM = 8;        // 期望启动核数
constexpr int64_t TILE_NUM = 8;         // 每核内分块数
constexpr int64_t BUFFER_NUM = 2;       // 与 op_kernel/addcmul.h 中的 BUFFER_NUM 一致
constexpr int64_t MAX_TOTAL_NUM = static_cast<int64_t>(0x7FFFFFFF);

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 1. 输入 shape 逐维相乘得到总元素数：全程 int64 累加，并做范围 / 动态维校验
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < inputShape->GetStorageShape().GetDimNum(); i++) {
        int64_t dim = inputShape->GetStorageShape().GetDim(i);
        if (dim < 0) {
            OP_LOGE(context, "dynamic dim is not supported, dim[%zu] = %ld", i, dim);
            return ge::GRAPH_FAILED;
        }
        totalNum *= dim;
        if (totalNum < 0 || totalNum > MAX_TOTAL_NUM) {
            OP_LOGE(context, "totalNum overflow: %ld", totalNum);
            return ge::GRAPH_FAILED;
        }
    }
    if (totalNum <= 0) {
        OP_LOGE(context, "totalNum is 0");
        return ge::GRAPH_FAILED;
    }

    // 2. 读取属性 value（float），经 tilingData 下发到 kernel 侧
    float value = 1.0f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valuePtr = attrs->GetAttrPointer<float>(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }

    // 3. 按 dtype 确定元素字节数与 32B 对齐粒度：fp32 -> 8 元素，fp16 / bf16 -> 16 元素
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16);
    int64_t typeSize = isHalf ? 2 : TYPE_SIZE;
    int64_t alignNum = UB_BLOCK_SIZE / typeSize;
    if (alignNum < 1) {
        alignNum = 1;
    }

    // 4. 分核：blockFactor 按 32B 向上对齐，再用对齐后的 blockFactor 反推实际核数，
    //    保证最后一核的余量 lastBlockLength ∈ (0, blockFactor]，各核元素数之和恰好等于 totalNum
    int64_t blockNum = (BLOCK_DIM > totalNum) ? totalNum : BLOCK_DIM;
    if (blockNum < 1) {
        blockNum = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockNum), alignNum);
    if (blockFactor < alignNum) {
        blockFactor = alignNum;
    }
    blockNum = CeilDiv(totalNum, blockFactor);

    // 5. 单轮 UB 处理元素数：blockFactor 按 TILE_NUM × BUFFER_NUM 折分后向下对齐到 32B
    int64_t ubFactor = FloorAlign(FloorDiv(blockFactor, TILE_NUM * BUFFER_NUM), alignNum);
    if (ubFactor < alignNum) {
        ubFactor = alignNum;
    }
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }

    // 6. 写入 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;
    context->GetRawTilingData()->SetDataSize(sizeof(AddcmulTilingData));

    // 7. 配置启动核数与 workspace 大小
    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // 8. 根据输入 dtype 选择 tilingKey（MODE_0 -> half，MODE_1 -> float，与 addcmul.cpp 一致）
    uint64_t tilingKey;
    if (isHalf) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
