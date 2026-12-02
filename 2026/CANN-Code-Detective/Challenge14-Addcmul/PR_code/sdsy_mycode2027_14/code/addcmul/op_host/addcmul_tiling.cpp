/*!
 * \file addcmul_tiling.cpp
 * \brief Addcmul 算子 Tiling 实现
 *
 * 计算 y = input + value * x1 * x2
 * Tiling 负责：
 *   1. 按输入 dtype 选择模板实例（float32 / float16）并下发 tilingKey
 *   2. 读取属性 value 并写入 AddcmulTilingData
 *   3. 根据总元素数、AI Core 数、UB 大小切分多核任务（blockFactor）与单次循环数据量（ubFactor）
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

// UB 单块字节数：DataCopy 搬入/搬出的最小对齐粒度
constexpr int64_t UB_BLOCK_SIZE = 32;
// 单元素 UB 开销（字节）：3 条 VECIN 队列 + 1 条 VECOUT 队列各按 BUFFER_NUM = 2 双缓冲，
// 再加 2 块 VECCALC 临时 Tensor（统一按 float 计算，4 字节/元素）
constexpr int64_t UB_BYTES_PER_ELEM_FP32 = 40;
constexpr int64_t UB_BYTES_PER_ELEM_FP16 = 24;
// UB 可用量打折系数（预留框架自身开销）
constexpr int64_t UB_USABLE_RATIO_NUM = 4;
constexpr int64_t UB_USABLE_RATIO_DEN = 5;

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

    // ---------- 1. 输入 dtype：决定元素字节数与 tilingKey 模板实例 ----------
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();

    int64_t dtypeSize = 0;
    uint64_t tilingKey;
    if (dtype == ge::DT_FLOAT) {
        dtypeSize = 4;
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_1);
    } else if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        dtypeSize = 2;
        tilingKey = GET_TPL_TILING_KEY(ADDCMUL_TPL_SCH_MODE_0);
    } else {
        OP_LOGE(context, "Addcmul only support float32 / float16, but get dtype = %d", static_cast<int32_t>(dtype));
        return ge::GRAPH_FAILED;
    }

    // ---------- 2. 属性 value：op_def 中注册的第 0 个属性，未下发时按 1.0 处理 ----------
    float value = 1.0f;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* valuePtr = attrs->GetAttrPointer<float>(0);
        if (valuePtr != nullptr) {
            value = *valuePtr;
        }
    }

    // ---------- 3. 总元素数：按 input 的 storage shape 各维相乘 ----------
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    int64_t totalLength = inputShapePtr->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(
        totalLength < 0,
        OP_LOGE(context, "get input shape size failed, totalLength = %lld", static_cast<long long>(totalLength)),
        return ge::GRAPH_FAILED);

    tiling->totalNum = totalLength;
    tiling->value = value;

    // 空 Tensor：不下发计算任务，单核直接返回
    if (totalLength == 0) {
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        context->SetBlockDim(1);
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    // ---------- 4. 多核切分：blockFactor = 每核元素数（按 32B 对齐） ----------
    int64_t alignNum = UB_BLOCK_SIZE / dtypeSize;  // fp32: 8, fp16: 16
    int64_t usedCoreNum = coreNum;
    // 数据量过小时减少用核，避免每核负载低于 MIN_SPLIT_THRESHOLD（启动开销大于收益）
    if (CeilDiv(totalLength, usedCoreNum) < MIN_SPLIT_THRESHOLD) {
        usedCoreNum = CeilDiv(totalLength, MIN_SPLIT_THRESHOLD);
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }
    if (usedCoreNum > coreNum) {
        usedCoreNum = coreNum;
    }

    int64_t blockFactor = CeilAlign(CeilDiv(totalLength, usedCoreNum), alignNum);
    OP_CHECK_IF(
        blockFactor <= 0,
        OP_LOGE(context, "blockFactor is invalid, blockFactor = %lld", static_cast<long long>(blockFactor)),
        return ge::GRAPH_FAILED);
    // 对齐后尾核可能没有数据，按实际需要回收核数
    usedCoreNum = CeilDiv(totalLength, blockFactor);

    // ---------- 5. 单次 UB 循环数据量：ubFactor = min(UB 容量上限, blockFactor) ----------
    int64_t bytesPerElem = (dtypeSize == TYPE_SIZE) ? UB_BYTES_PER_ELEM_FP32 : UB_BYTES_PER_ELEM_FP16;
    int64_t usableUbSize = static_cast<int64_t>(ubSize) * UB_USABLE_RATIO_NUM / UB_USABLE_RATIO_DEN;
    int64_t ubFactor = FloorAlign(usableUbSize / bytesPerElem, alignNum);
    if (ubFactor > blockFactor) {
        ubFactor = blockFactor;
    }
    if (ubFactor < alignNum) {
        ubFactor = alignNum;
    }

    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);

    OP_LOGI(context, "Addcmul tiling: dtypeSize=%lld totalNum=%lld blockFactor=%lld ubFactor=%lld blockDim=%lld value=%f",
            static_cast<long long>(dtypeSize), static_cast<long long>(totalLength),
            static_cast<long long>(blockFactor), static_cast<long long>(ubFactor),
            static_cast<long long>(usedCoreNum), static_cast<double>(value));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddcmul([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AddcmulCompileInfo {};

IMPL_OP_OPTILING(Addcmul).Tiling(AddcmulTilingFunc).TilingParse<AddcmulCompileInfo>(TilingParseForAddcmul);

} // namespace optiling
