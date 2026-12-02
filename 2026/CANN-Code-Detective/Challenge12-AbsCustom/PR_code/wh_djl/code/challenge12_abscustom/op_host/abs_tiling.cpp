/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t TYPE_SIZE = 4;
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int64_t UB_BLOCK_BYTES = 32;   // Ascend910B UB 访问粒度（字节）
constexpr int64_t QUEUE_BUFFER_NUM = 2;  // 与 kernel 侧 BUFFER_NUM 保持一致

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

static inline int64_t GetDataTypeSize(const ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
            return 8;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1;
        default:
            return TYPE_SIZE;
    }
}

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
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

    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    // TilingContext::GetInputShape 返回 StorageShape*，需先取 Shape 再读维度
    const gert::StorageShape* inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape inputShape = EnsureNotScalar(inputShapePtr->GetStorageShape());

    const int64_t typeSize = GetDataTypeSize(inputDesc->GetDataType());
    const int64_t ubAlignNum = UB_BLOCK_BYTES / typeSize;  // fp32:8 元素，fp16/bf16:16 元素

    const int64_t dimNum = static_cast<int64_t>(inputShape.GetDimNum());
    int64_t totalNum = 1;
    for (int64_t i = 0; i < dimNum; ++i) {
        totalNum *= static_cast<int64_t>(inputShape.GetDim(i));
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = 1;
    tiling->ubFactor = 0;
    int64_t blockDim = 1;

    if (totalNum > 0) {
        // 1) 核间切分：数据量过小时不拆多核，避免同步开销大于收益
        int64_t splitCoreNum = totalNum < MIN_SPLIT_THRESHOLD ? 1 : coreNum;
        if (splitCoreNum < 1) {
            splitCoreNum = 1;
        }

        // 2) 每核元素数向上对齐到 UB block 整数倍，保证搬运首地址与长度均对齐
        int64_t blockFactor = CeilAlign(CeilDiv(totalNum, splitCoreNum), ubAlignNum);
        if (blockFactor < ubAlignNum) {
            blockFactor = ubAlignNum;
        }
        blockDim = CeilDiv(totalNum, blockFactor);
        if (blockDim > splitCoreNum) {
            blockDim = splitCoreNum;
        }
        if (blockDim < 1) {
            blockDim = 1;
        }

        // 3) 单次 UB 搬运量受双 buffer 容量限制，同样对齐到 UB block
        int64_t perBufferNum = FloorAlign(
            static_cast<int64_t>(ubSize / QUEUE_BUFFER_NUM / typeSize), ubAlignNum);
        if (perBufferNum < ubAlignNum) {
            perBufferNum = ubAlignNum;
        }

        tiling->blockFactor = blockFactor;
        tiling->ubFactor = blockFactor < perBufferNum ? blockFactor : perBufferNum;
    }

    context->SetBlockDim(blockDim);

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);
    } else {
        tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
