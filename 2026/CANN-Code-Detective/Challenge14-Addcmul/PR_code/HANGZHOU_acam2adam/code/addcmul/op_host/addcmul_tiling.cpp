/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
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
    // ---- 1. 平台信息 & workspace ----
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // ---- 2. 读取输入 shape / dtype / 属性 ----
    const gert::StorageShape* inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& inputShape = inputShapePtr->GetOriginShape();

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = 0;
    switch (dtype) {
        case ge::DT_FLOAT:
            typeSize = TYPE_SIZE;
            break;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            typeSize = 2;
            break;
        default:
            OP_LOGE(context, "Addcmul only supports float32/float16/bfloat16, got %d", static_cast<int32_t>(dtype));
            return ge::GRAPH_FAILED;
    }

    // ---- 3. 计算总元素数（三输入同形，输出同形）----
    int64_t totalNum = 1;
    const size_t dimNum = inputShape.GetDimNum();
    for (size_t i = 0; i < dimNum; ++i) {
        totalNum *= inputShape.GetDim(i);
    }
    OP_CHECK_IF(totalNum <= 0, OP_LOGE(context, "invalid totalNum"), return ge::GRAPH_FAILED);

    // ---- 4. 由 UB 容量反推 ubFactor ----
    // 三路输入 + 一路输出，队列按双缓冲编排：单元素占用 (3+1)*2*typeSize 字节
    constexpr int64_t BUFFER_NUM = 2;
    constexpr int64_t QUEUE_NUM = 4;
    int64_t bytesPerElem = QUEUE_NUM * BUFFER_NUM * typeSize;
    // half/bf16 分支 kernel 内还会开 2 个 float 临时 buffer 做精度提升，每元素额外 2*4 字节
    if (typeSize < TYPE_SIZE) {
        bytesPerElem += 2 * TYPE_SIZE;
    }

    int64_t usableUb = static_cast<int64_t>(ubSize);
    usableUb -= usableUb / 8;  // 预留 1/8 给系统及临时 buffer
    int64_t ubFactor = FloorDiv(usableUb, bytesPerElem);

    // 按 UB block 对齐（GetUbBlockSize 以字节计，换算成元素数）
    int64_t alignUnit = FloorDiv(static_cast<int64_t>(GetUbBlockSize(context)), typeSize);
    if (alignUnit < 1) {
        alignUnit = 1;
    }
    ubFactor = FloorAlign(ubFactor, alignUnit);
    if (ubFactor < 1) {
        ubFactor = alignUnit;
    }
    if (ubFactor > totalNum) {
        // 保持与 UB block 对齐，避免尾块 DataCopyPad 越界写 UB
        ubFactor = CeilAlign(totalNum, alignUnit);
    }

    // ---- 5. 多核切分 ----
    int64_t blockDim = CeilDiv(totalNum, MIN_SPLIT_THRESHOLD);
    if (blockDim > coreNum) {
        blockDim = coreNum;
    }
    if (blockDim < 1) {
        blockDim = 1;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blockDim), alignUnit);
    blockDim = CeilDiv(totalNum, blockFactor);

    // ---- 6. 标量属性 value（默认 1.0）----
    float value = 1.0f;
    const float* valuePtr = attrs->GetAttrPointer<float>(0);
    if (valuePtr != nullptr) {
        value = *valuePtr;
    }

    // ---- 7. 写 tiling data ----
    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;

    context->SetBlockDim(blockDim);

    // 根据输入 dtype 选择 kernel 模板分支
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else if (dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_2);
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
