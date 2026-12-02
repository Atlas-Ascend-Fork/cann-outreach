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
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t QUEUE_COUNT = 4;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape)
{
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

    // 获取输入 shape 和总元素数
    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    const gert::Shape& inputShape = inputStorageShape->GetStorageShape();
    int64_t totalNum = 1;
    for (size_t i = 0; i < inputShape.GetDimNum(); i++) {
        totalNum *= inputShape.GetDim(i);
    }

    // 获取 dtype 和类型大小
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    int64_t typeSize = (dtype == ge::DT_FLOAT16) ? TYPE_SIZE_FP16 : TYPE_SIZE_FP32;
    int64_t alignElements = 32 / typeSize;

    // 获取 value 属性
    float value = 0.0f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valuePtr = attrs->GetAttrPointer<float>(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }

    // 计算 blockFactor（每个核处理的元素数），按 32B 对齐
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    blockFactor = CeilAlign(blockFactor, alignElements);
    if (blockFactor <= 0) {
        blockFactor = alignElements;
    }

    // 计算 ubFactor（每次 UB 循环处理的元素数）
    // float32: 4 个队列 × BUFFER_NUM = 8 个 buffer 槽 × typeSize
    // float16: 4 个队列 × BUFFER_NUM × typeSize + 3 个 float32 work buffer × 4
    int64_t bytesPerElement;
    if (dtype == ge::DT_FLOAT16) {
        // 4*2*2 + 3*4 = 16 + 12 = 28 bytes per element
        bytesPerElement = BUFFER_NUM * QUEUE_COUNT * typeSize + 3 * TYPE_SIZE_FP32;
    } else {
        // 4*2*4 = 32 bytes per element
        bytesPerElement = BUFFER_NUM * QUEUE_COUNT * typeSize;
    }
    int64_t maxUbFactor = static_cast<int64_t>(ubSize) / bytesPerElement;
    int64_t ubFactor = FloorAlign(maxUbFactor, alignElements);
    if (ubFactor <= 0) {
        ubFactor = alignElements;
    }
    if (ubFactor > blockFactor) {
        ubFactor = CeilAlign(blockFactor, alignElements);
        if (ubFactor > maxUbFactor) {
            ubFactor = FloorAlign(maxUbFactor, alignElements);
            if (ubFactor <= 0) {
                ubFactor = alignElements;
            }
        }
    }

    // 设置 tiling 数据
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->value = value;

    // 设置 blockDim
    uint32_t blockDim = (totalNum > 0) ? static_cast<uint32_t>(CeilDiv(totalNum, blockFactor)) : 1;
    context->SetBlockDim(blockDim);

    // 根据 dtype 选择 tilingKey
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT16) {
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
