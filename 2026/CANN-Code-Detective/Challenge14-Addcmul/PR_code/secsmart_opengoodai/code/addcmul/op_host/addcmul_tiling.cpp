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
    // TODO: 实现 Tiling 逻辑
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

    // TODO: 设置 tiling 数据
    // 输入 shape 逐维相乘得到总元素数
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t totalNum = 1;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); i++) {
        totalNum *= xShape->GetStorageShape().GetDim(i);
    }

    OP_CHECK_IF(
        totalNum <= 0,
        OP_LOGE(context, "totalNum is 0, empty tensor"),
        return ge::GRAPH_FAILED);

    // 读取属性 value（float，可选，缺省 1.0），经 tilingData 下发到 kernel 侧使用
    const float* valuePtr = context->GetAttrs()->GetAttrPointer<float>(0);
    float value = (valuePtr != nullptr) ? *valuePtr : 1.0f;

    // 分级多核（11/12 期实测结论）：小块 16 核，大块 20 核
    int64_t usedCore = 1;
    if (totalNum >= 1) {
        usedCore = (totalNum < 32768) ? 16 : 20;
        if (usedCore > coreNum) {
            usedCore = coreNum;
        }
    }
    int64_t blockFactor = totalNum / usedCore;
    blockFactor = blockFactor / 8 * 8;  // 8 元素对齐（fp16 半对齐，覆盖两 dtype）
    if (blockFactor <= 0) {
        blockFactor = totalNum;
        usedCore = 1;
    }

    // ubFactor 为每次 UB 搬运/计算的元素数：
    // UB 内存份数 = 队列（3 输入 + 1 输出）×BUFFER_NUM + 临时张量 2，
    // 按 TYPE_SIZE 保守预算，并按 32 个元素（32B）对齐
    constexpr int64_t QUE_BUFFER_NUM = 2;  // 与 kernel 侧 BUFFER_NUM 保持一致
    constexpr int64_t TMP_TENSOR_NUM = 2;  // Compute 阶段临时张量数（value/mul）
    constexpr int64_t ALIGN_ELE = 32;      // 32B 对齐对应的最小元素数（按最大 dtype 4B 计）
    int64_t maxUbElems = ubSize / (TYPE_SIZE * (4 * QUE_BUFFER_NUM + TMP_TENSOR_NUM));
    int64_t ubFactor = (blockFactor < maxUbElems) ? blockFactor : maxUbElems;
    constexpr int64_t UB_FACTOR_CAP = 2048;  // 真机扫描最优：每块 2048 元素
    ubFactor = ubFactor / ALIGN_ELE * ALIGN_ELE;
    if (ubFactor <= 0) {
        ubFactor = ALIGN_ELE;
    }

    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;  // 每核基础长度（尾核由 kernel 侧兜底剩余）
    tiling->ubFactor = ubFactor;
    tiling->value = value;

    context->SetBlockDim(static_cast<uint32_t>(usedCore));  // 分级多核：小块 16 核，大块 20 核

    // 根据输入 dtype 选择 tilingKey
    uint64_t tilingKey;
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc != nullptr && (inputDesc->GetDataType() == ge::DT_FLOAT16 || inputDesc->GetDataType() == ge::DT_BF16)) {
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
