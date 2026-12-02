/*!
 * \file abs_tiling.cpp
 * \brief Abs 算子 Tiling 实现
 */

#include "register/op_def_registry.h"
#include "../op_kernel/abs_tiling_data.h"
#include "../op_kernel/abs_tiling_key.h"

namespace optiling {

namespace {

constexpr int64_t CORE_NUM = 8;           // 启动核数（8×2048 = 16384，正好覆盖 8×2048 输入）
constexpr int64_t UB_MAX_ELEMENTS = 8192; // 单次 UB 处理元素上限（float 下 32KB，远小于 UB 容量）

inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

inline int64_t CeilAlign(int64_t val, int64_t align)
{
    return CeilDiv(val, align) * align;
}

} // namespace

static ge::graphStatus AbsTilingFunc(gert::TilingContext* context)
{
    AbsTilingData* tiling = context->GetTilingData<AbsTilingData>();
    const gert::StorageShape* xShape = context->GetInputShape(0);
    auto inputDesc = context->GetInputDesc(0);
    if (tiling == nullptr || xShape == nullptr || inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 输入总元素数（ND 逐维相乘）
    int64_t totalNum = xShape->GetStorageShape().GetShapeSize();
    if (totalNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 2. dtype：决定字节宽度、32B 对齐基数与 tilingKey（0 -> float，1 -> half）
    const ge::DataType dtype = inputDesc->GetDataType();
    const int64_t typeSize = (dtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t alignNum = 32 / typeSize;
    const uint64_t tilingKey = (dtype == ge::DT_FLOAT16)
                                   ? GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_1)
                                   : GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_0);

    // 3. 多核切分：按核数均分后向 32B 向上对齐，避免非对齐搬运
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNum, CORE_NUM), alignNum);
    // 4. 核内切分：一次搬完整段（仅当超过 UB 上限时才在核内循环分段）
    const int64_t ubFactor = blockFactor < UB_MAX_ELEMENTS ? blockFactor : UB_MAX_ELEMENTS;

    tiling->totalNum = totalNum;
    tiling->blockFactor = static_cast<int32_t>(blockFactor);
    tiling->ubFactor = static_cast<int32_t>(ubFactor);

    context->SetBlockDim(static_cast<uint32_t>(CORE_NUM));
    context->SetTilingKey(tilingKey);

    // 5. 无需额外 workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAbs([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AbsCompileInfo {};

IMPL_OP_OPTILING(Abs).Tiling(AbsTilingFunc).TilingParse<AbsCompileInfo>(TilingParseForAbs);

} // namespace optiling