/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 */

#include <algorithm>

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
constexpr int64_t BLOCK_BYTES = 32;   // GM/UB 搬运的对齐粒度
constexpr int64_t BUFFER_NUM = 2;     // 输入/输出队列各分配 2 块做双缓冲
constexpr int64_t INPUT_NUM = 3;      // input、x1、x2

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

// 读取 value 属性；属性缺失时退回默认值
static float GetValueAttr(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ADDCMUL_DEFAULT_VALUE;
    }
    const float* valuePtr = attrs->GetFloat(0);
    if (valuePtr == nullptr) {
        valuePtr = attrs->GetAttrPointer<float>(0);
    }
    return (valuePtr == nullptr) ? ADDCMUL_DEFAULT_VALUE : *valuePtr;
}

static ge::graphStatus AddcmulTilingFunc(gert::TilingContext* context)
{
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

    // 1) 取 dtype / 对齐粒度（float:8, half:16 个元素 = 32B）
    const auto* inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const bool isHalf = (inputDesc->GetDataType() == ge::DT_FLOAT16 ||
                         inputDesc->GetDataType() == ge::DT_BF16);
    const int64_t typeSize = isHalf ? 2 : TYPE_SIZE;
    const int64_t alignElems = BLOCK_BYTES / typeSize;

    // 2) 统计元素总数（三路输入同 shape，输出与输入同 shape）
    const gert::StorageShape* storageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, storageShape);
    const gert::Shape shape = EnsureNotScalar(storageShape->GetStorageShape());
    int64_t totalNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        totalNum *= shape.GetDim(i);
    }
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid input shape"), return ge::GRAPH_FAILED);

    // 三路输入等元素数（同一 flatten 下标即可一一对应）；不支持需要真正广播的场景
    for (size_t i = 1; i < static_cast<size_t>(INPUT_NUM); ++i) {
        const gert::StorageShape* otherShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, otherShape);
        const gert::Shape other = EnsureNotScalar(otherShape->GetStorageShape());
        int64_t otherNum = 1;
        for (size_t d = 0; d < other.GetDimNum(); ++d) {
            otherNum *= other.GetDim(d);
        }
        OP_CHECK_IF(otherNum != totalNum,
                    OP_LOGE(context, "input element count mismatch, broadcast is not supported"),
                    return ge::GRAPH_FAILED);
    }

    // 3) 多核切分：每核至少 MIN_SPLIT_THRESHOLD 个元素，块长按 32B 对齐
    const int64_t splitNum = (totalNum > 0) ? totalNum : 1;
    int64_t usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, MIN_SPLIT_THRESHOLD)));
    int64_t blockFactor = CeilAlign(CeilDiv(splitNum, usedCoreNum), alignElems);
    if (blockFactor < alignElems) {
        blockFactor = alignElems;
    }
    usedCoreNum = std::min(coreNum, std::max<int64_t>(1, CeilDiv(splitNum, blockFactor)));

    // 4) UB 切分：3 路输入 + 1 路输出各 2 块双缓冲；half 分支另需 4 块 float 中间缓冲
    const int64_t ioBytesPerElem = (INPUT_NUM + 1) * BUFFER_NUM * typeSize;
    const int64_t castBytesPerElem = isHalf ? (INPUT_NUM + 1) * static_cast<int64_t>(sizeof(float)) : 0;
    const int64_t bytesPerElem = ioBytesPerElem + castBytesPerElem;
    int64_t ubCapacity = FloorAlign(static_cast<int64_t>(ubSize) / bytesPerElem, alignElems);
    if (ubCapacity < alignElems) {
        ubCapacity = alignElems;
    }
    const int64_t ubFactor = std::min(blockFactor, ubCapacity);

    // 5) 填充 tiling 数据，并把 value 属性透传给 kernel
    AddcmulTilingData* tiling = context->GetTilingData<AddcmulTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->valueTag = ADDCMUL_VALUE_TAG;
    tiling->value = GetValueAttr(context);

    auto* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    rawTilingData->SetDataSize(sizeof(AddcmulTilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 根据输入 dtype 选择 tilingKey：half -> mode 0，float -> mode 1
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
