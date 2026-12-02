#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include <algorithm>
#include <limits>
#include <vector>
#include "../op_kernel/less_equal_tiling_data.h"
namespace LessEqualHost {
// Shape inference accepts -1 as an unknown dimension.
inline bool BroadcastShape(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                           std::vector<int64_t>& result)
{
    const size_t rank = std::max(a.size(), b.size());
    if (rank > LESSEQUAL_MAX_RANK) return false;
    result.assign(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t x = i < rank - a.size() ? 1 : a[i - (rank - a.size())];
        const int64_t y = i < rank - b.size() ? 1 : b[i - (rank - b.size())];
        if (x < -1 || y < -1) return false;
        if (x == y) result[i] = x;
        else if (x == 1) result[i] = y;
        else if (y == 1) result[i] = x;
        else if (x == -1) result[i] = y;
        else if (y == -1) result[i] = x;
        else return false;
    }
    return true;
}
inline bool ElementCount(const std::vector<int64_t>& dims, int64_t& count)
{
    count = 1;
    for (auto d : dims) if (d < 0) return false;
    if (std::find(dims.begin(), dims.end(), 0) != dims.end()) { count = 0; return true; }
    for (auto d : dims) {
        if (count > std::numeric_limits<int64_t>::max() / d) return false;
        count *= d;
    }
    return true;
}
inline int64_t CeilDiv(int64_t n, int64_t d) { return n / d + (n % d != 0); }
inline bool MakePlan(const std::vector<int64_t>& a, const std::vector<int64_t>& b,
                     int64_t typeSize, uint64_t ubSize, int64_t cores,
                     LessEqualTilingData& data, uint32_t& blocks)
{
    std::vector<int64_t> shape;
    int64_t aCount, bCount, count;
    if ((typeSize != 2 && typeSize != 4) || cores <= 0 || ubSize <= 1024 ||
        !BroadcastShape(a, b, shape) || !ElementCount(a, aCount) ||
        !ElementCount(b, bCount) || !ElementCount(shape, count)) return false;
    if (aCount > std::numeric_limits<int64_t>::max() / typeSize ||
        bCount > std::numeric_limits<int64_t>::max() / typeSize ||
        cores > std::numeric_limits<uint32_t>::max()) return false;
    // Double buffered inputs/output, two half temporaries, packed mask, alignment reserve.
    const uint64_t capacity = std::min<uint64_t>(8192, (ubSize - 1024) / (4 * typeSize + 7));
    const int64_t ubCapacity = static_cast<int64_t>(capacity / 128 * 128);
    if (ubCapacity == 0) return false;
    data = LessEqualTilingData{};
    data.totalNum = count;
    const int64_t wanted = std::max<int64_t>(1, std::min(cores, CeilDiv(count, 1024)));
    const int64_t perBlock = CeilDiv(count, wanted);
    if (perBlock > std::numeric_limits<int64_t>::max() - 127) return false;
    data.blockFactor = std::max<int64_t>(128, CeilDiv(perBlock, 128) * 128);
    data.ubFactor = std::min(data.blockFactor, ubCapacity);
    blocks = static_cast<uint32_t>(std::max<int64_t>(1, CeilDiv(count, data.blockFactor)));
    if (a == b || count == 0) return true;
    data.broadcastRank = static_cast<int64_t>(shape.size());
    int64_t aStride = 1, bStride = 1;
    for (int64_t i = data.broadcastRank - 1; i >= 0; --i) {
        const int64_t ai = i - (data.broadcastRank - static_cast<int64_t>(a.size()));
        const int64_t bi = i - (data.broadcastRank - static_cast<int64_t>(b.size()));
        const int64_t ad = ai < 0 ? 1 : a[ai];
        const int64_t bd = bi < 0 ? 1 : b[bi];
        data.outputDims[i] = shape[i];
        data.x1Strides[i] = ad == 1 ? 0 : aStride;
        data.x2Strides[i] = bd == 1 ? 0 : bStride;
        aStride *= ad;
        bStride *= bd;
    }
    return true;
}
}
#include "../op_kernel/less_equal_tiling_key.h"
namespace optiling {
static ge::graphStatus LessEqualTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) return ge::GRAPH_FAILED;
    const auto* a = context->GetInputShape(0);
    const auto* b = context->GetInputShape(1);
    const auto* out = context->GetOutputShape(0);
    const auto* aDesc = context->GetInputDesc(0);
    const auto* bDesc = context->GetInputDesc(1);
    const auto* yDesc = context->GetOutputDesc(0);
    if (a == nullptr || b == nullptr || out == nullptr || aDesc == nullptr ||
        bDesc == nullptr || yDesc == nullptr) return ge::GRAPH_FAILED;
    const auto dtype = aDesc->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) ||
        bDesc->GetDataType() != dtype || yDesc->GetDataType() != ge::DT_BOOL) {
        OP_LOGE(context, "Expected matching float16/float32 inputs and a bool output");
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto* data = context->GetTilingData<LessEqualTilingData>();
    auto* raw = context->GetRawTilingData();
    if (data == nullptr || raw == nullptr) return ge::GRAPH_FAILED;
    std::vector<int64_t> ad, bd, shape;
    const auto& as = a->GetStorageShape();
    const auto& bs = b->GetStorageShape();
    for (size_t i = 0; i < as.GetDimNum(); ++i) ad.push_back(as.GetDim(i));
    for (size_t i = 0; i < bs.GetDimNum(); ++i) bd.push_back(bs.GetDim(i));
    if (!LessEqualHost::BroadcastShape(ad, bd, shape)) return ge::GRAPH_FAILED;
    const auto& ys = out->GetStorageShape();
    if (ys.GetDimNum() != shape.size()) return ge::GRAPH_FAILED;
    for (size_t i = 0; i < shape.size(); ++i) if (ys.GetDim(i) != shape[i]) return ge::GRAPH_FAILED;
    uint32_t blocks = 1;
    if (!LessEqualHost::MakePlan(ad, bd, dtype == ge::DT_FLOAT16 ? 2 : 4,
                               ubSize, platform.GetCoreNumAiv(), *data, blocks)) {
        OP_LOGE(context, "Invalid shape or insufficient platform resources");
        return ge::GRAPH_FAILED;
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) return ge::GRAPH_FAILED;
    workspace[0] = 0;
    raw->SetDataSize(sizeof(LessEqualTilingData));
    context->SetBlockDim(blocks);
    context->SetTilingKey(dtype == ge::DT_FLOAT16
        ? GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LESSEQUAL_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLessEqual(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct LessEqualCompileInfo {};
IMPL_OP_OPTILING(LessEqual).Tiling(LessEqualTilingFunc).TilingParse<LessEqualCompileInfo>(TilingParseForLessEqual);
}
