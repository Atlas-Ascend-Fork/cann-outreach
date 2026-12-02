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

namespace {

// 自包含的对齐助手，避免依赖外部工具库
inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t CeilAlign(int64_t val, int64_t align)
{
    return CeilDiv(val, align) * align;
}

inline int64_t FloorAlign(int64_t val, int64_t align)
{
    return val / align * align;
}

// 每核至少分到的元素数：小 shape 下减少核数可显著降低多核启动开销
constexpr int64_t MIN_ELEM_PER_CORE = 2048;

} // namespace

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    // 1. 平台信息：AIV 向量核数与单核 UB 容量
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    int64_t coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // 2. 输入总元素数（ND 逐维相乘，标量按 1 处理）
    const gert::StorageShape* inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t totalNum = inShape->GetStorageShape().GetShapeSize();
    if (totalNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 3. 输入 dtype：决定元素宽度、32B 对齐基数与 tilingKey 模板实例
    auto inDesc = context->GetInputDesc(0);
    if (inDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t typeSize;
    uint64_t tilingKey;
    switch (inDesc->GetDataType()) {
        case ge::DT_FLOAT:
            typeSize = 4; // sizeof(float)
            tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT);
            break;
        case ge::DT_FLOAT16:
            typeSize = 2; // sizeof(half)
            tilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_HALF);
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    int64_t elemPer32B = 32 / typeSize; // 一次 DataCopy 对齐 32B 对应的元素数

    // 4. 多核切分：每核至少分到 MIN_ELEM_PER_CORE 个元素再启核——小 shape 用满全部核时
    //    单核负载过小，多核启动/调度开销反而超过计算本身；tilingData 如实记录切分参数
    int64_t blocks = CeilDiv(totalNum, MIN_ELEM_PER_CORE);
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > coreNum) {
        blocks = coreNum;
    }
    int64_t blockFactor = CeilAlign(CeilDiv(totalNum, blocks), elemPer32B);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);

    // 5. 核内切分：单块上限受 UB 容量约束（预留 1KB，输入/输出两队列 × 双缓冲共 4 块分摊）
    int64_t ubCapacity = (static_cast<int64_t>(ubSize) - 1024) / (4 * typeSize);
    ubCapacity = FloorAlign(ubCapacity, elemPer32B);
    int64_t ubFactor = blockFactor < ubCapacity ? blockFactor : ubCapacity;

    // 6. 落盘 tiling 数据并配置运行参数
    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(tilingKey);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling
