#include <algorithm>
#include <cstdint>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/logaddexp_tiling_data.h"
#include "../op_kernel/logaddexp_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

struct LogaddexpPlan {
    int64_t blockFactor;
    uint64_t packedSmall;
    uint64_t fallbackCfg;
    int64_t usedCores;
    uint32_t schMode;
};

constexpr int64_t FP32_SINGLE_SWEET_MAX_BF = 5632;
constexpr int64_t NORM_MODE_MAX_ELEMS = 16256;
constexpr int64_t PACKED_MAX_TOTAL = 1048575;
constexpr int64_t PACKED_MAX_U16 = 65535;
constexpr int64_t STREAM_PACKED_MAX_TOTAL = 268435455;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t MIN_UB_SIZE_BYTES = 8192U;

inline uint64_t PackSmallMeta(int64_t totalNum, int64_t blockFactor, int64_t sliceVal, int64_t aux)
{
    uint64_t t = static_cast<uint64_t>(totalNum) & NsLogaddexpMeta::kTotalMask;
    uint64_t b = static_cast<uint64_t>(blockFactor) & NsLogaddexpMeta::kBfMask;
    uint64_t s = static_cast<uint64_t>(sliceVal) & NsLogaddexpMeta::kStrideMask;
    uint64_t a = static_cast<uint64_t>(aux) & NsLogaddexpMeta::kAuxMask;
    return t
        | (b << NsLogaddexpMeta::kBfShift)
        | (s << NsLogaddexpMeta::kStrideShift)
        | (a << NsLogaddexpMeta::kAuxShift);
}

inline uint64_t PackStream6Fast(int64_t totalNum, int64_t blockFactor, int64_t firstTile, int64_t ubf)
{
    uint64_t t = static_cast<uint64_t>(totalNum) & NsLogaddexpMeta::kS6TotalMask;
    uint64_t b = static_cast<uint64_t>(blockFactor >> 7) & NsLogaddexpMeta::kS6BfMask;
    uint64_t f = static_cast<uint64_t>(firstTile >> 7) & NsLogaddexpMeta::kS6FtMask;
    uint64_t u = static_cast<uint64_t>(ubf >> 7) & NsLogaddexpMeta::kS6UbfMask;
    return t
        | (b << NsLogaddexpMeta::kS6BfShift)
        | (f << NsLogaddexpMeta::kS6FtShift)
        | (u << NsLogaddexpMeta::kS6UbfShift);
}

inline uint64_t PackStreamFallback(int64_t ubf, int64_t firstTile, int64_t sliceVal)
{
    return (static_cast<uint64_t>(ubf) & 0xFFFFULL)
        | ((static_cast<uint64_t>(firstTile) & 0xFFFFULL) << 16)
        | ((static_cast<uint64_t>(sliceVal) & 0xFFFFULL) << 32);
}

inline int64_t ComputeSliceBytes(uint64_t ubSize)
{
    int64_t raw = FloorAlign<int64_t>(static_cast<int64_t>(ubSize / 6U), 512);
    if (raw >= 1024) {
        return raw - 256;
    }
    return std::max<int64_t>(256, raw);
}

inline int64_t SelectFp32Cores(int64_t totalNum, int64_t coreNum)
{
    if (totalNum <= 512) {
        return 1;
    }
    if (totalNum <= 1536) {
        return std::min<int64_t>(coreNum, 2);
    }
    if (totalNum <= 4096) {
        return std::min<int64_t>(coreNum, 3);
    }
    if (totalNum <= 8192) {
        return std::min<int64_t>(coreNum, 4);
    }
    if (totalNum <= 24576) {
        return std::min<int64_t>(coreNum, 6);
    }
    if (totalNum <= 49152) {
        return std::min<int64_t>(coreNum, 12);
    }
    if (totalNum <= 81920) {
        return std::min<int64_t>(coreNum, 16);
    }
    if (totalNum <= 163840) {
        return std::min<int64_t>(coreNum, 20);
    }
    if (totalNum <= 655360) {
        return std::min<int64_t>(coreNum, 32);
    }
    return coreNum;
}

inline int64_t ComputeWarmStartTile(int64_t blockFactor, int64_t ubf, int64_t alignUnit)
{
    int64_t nTiles = CeilDiv<int64_t>(blockFactor, ubf);
    if (nTiles < 3 || nTiles > 32 || ubf <= 2048) {
        return 0;
    }
    int64_t rem = blockFactor % ubf;
    if (rem == 0) {
        rem = ubf;
    }
    if (rem >= 2560 && rem <= 6144) {
        int64_t ft = FloorAlign<int64_t>(rem / 2, alignUnit);
        if (ft >= 1280 && ft < ubf) {
            return ft;
        }
    }
    int64_t mid = FloorAlign<int64_t>((rem + ubf) / 2, alignUnit);
    int64_t hi = std::min<int64_t>(3072, ubf - alignUnit);
    int64_t ft = std::max<int64_t>(1536, std::min<int64_t>(hi, mid));
    ft = FloorAlign<int64_t>(ft, alignUnit);
    return (ft >= alignUnit && ft < ubf) ? ft : 0;
}

inline LogaddexpPlan PlanFp32(int64_t totalNum, uint64_t ubSize, int64_t coreNum)
{
    int64_t sliceBytes = ComputeSliceBytes(ubSize);
    int64_t sliceFloats = sliceBytes / static_cast<int64_t>(sizeof(float));
    int64_t maxUb6 = FloorAlign<int64_t>(std::max<int64_t>(128, sliceFloats - 64), 128);
    if (maxUb6 > NORM_MODE_MAX_ELEMS) {
        maxUb6 = NORM_MODE_MAX_ELEMS;
    }
    int64_t maxStagger6 = 2 * maxUb6;

    int64_t desiredCores = SelectFp32Cores(totalNum, coreNum);
    int64_t blockFactor = 1;
    int64_t usedCores = 1;
    if (totalNum < 128) {
        blockFactor = totalNum;
        usedCores = 1;
    } else {
        int64_t alignUnit = (totalNum <= 24576) ? 64 : 128;
        blockFactor = CeilAlign<int64_t>(CeilDiv<int64_t>(totalNum, desiredCores), alignUnit);
        usedCores = CeilDiv<int64_t>(totalNum, blockFactor);
    }

    bool canPack = (totalNum <= PACKED_MAX_TOTAL) && (blockFactor <= PACKED_MAX_U16) && (sliceFloats <= PACKED_MAX_U16);
    bool aligned = ((totalNum & 7) == 0) && ((blockFactor & 7) == 0);
    if (canPack && blockFactor <= std::min<int64_t>(FP32_SINGLE_SWEET_MAX_BF, maxUb6)) {
        uint32_t mode = aligned ? static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_0)
                                : static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_1);
        uint64_t packed = PackSmallMeta(totalNum, blockFactor, sliceFloats, 0);
        return {blockFactor, packed, 0ULL, usedCores, mode};
    }

    if (canPack && blockFactor <= maxStagger6) {
        int64_t hA33 = (((blockFactor * 33) / 100) + 63) & ~63;
        int64_t hB33Max = CeilAlign<int64_t>(blockFactor - hA33, 64);
        int64_t hA50 = (((blockFactor + 1) >> 1) + 63) & ~63;
        int64_t hA = (hA33 >= 64 && hA33 < blockFactor && hA33 <= maxUb6 && hB33Max <= maxUb6) ? hA33 : hA50;
        int64_t hARep = hA >> 6;
        uint32_t mode = aligned ? static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_2)
                                : static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_3);
        uint64_t packed = PackSmallMeta(totalNum, blockFactor, sliceFloats, hARep);
        return {blockFactor, packed, 0ULL, usedCores, mode};
    }

    int64_t firstTile = ComputeWarmStartTile(blockFactor, maxUb6, 128);
    uint32_t mode = aligned ? static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_5)
                            : static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_4);
    bool canPackStream = (totalNum <= STREAM_PACKED_MAX_TOTAL)
        && ((blockFactor & 127) == 0) && ((blockFactor >> 7) <= 0xFFFFF)
        && ((firstTile & 127) == 0) && ((firstTile >> 7) <= 0xFF)
        && ((maxUb6 & 127) == 0) && ((maxUb6 >> 7) <= 0xFF)
        && (sliceFloats == maxUb6 + 64);
    if (canPackStream) {
        uint64_t packed = PackStream6Fast(totalNum, blockFactor, firstTile, maxUb6);
        return {blockFactor, packed, 0ULL, usedCores, mode};
    }
    uint64_t fb = PackStreamFallback(maxUb6, firstTile, sliceFloats);
    return {blockFactor, 0ULL, fb, usedCores, mode};
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize < MIN_UB_SIZE_BYTES, OP_LOGE(context, "ubSize is too small"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogaddexpTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* xDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* yDesc = context->GetInputDesc(1);
    const gert::CompileTimeTensorDesc* zDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, zDesc);

    ge::DataType dtype = xDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT,
                OP_LOGE(context, "Unsupported dtype for Logaddexp"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDesc->GetDataType() != dtype || zDesc->GetDataType() != dtype,
                OP_LOGE(context, "Input/output dtype mismatch"), return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::StorageShape* yShape = context->GetInputShape(1);
    const gert::StorageShape* zShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const gert::Shape& xs = xShape->GetStorageShape();
    const gert::Shape& ys = yShape->GetStorageShape();
    OP_CHECK_IF(xs.GetDimNum() != ys.GetDimNum(),
                OP_LOGE(context, "x and y rank mismatch"), return ge::GRAPH_FAILED);
    for (size_t i = 0; i < xs.GetDimNum(); ++i) {
        OP_CHECK_IF(xs.GetDim(i) != ys.GetDim(i),
                    OP_LOGE(context, "x and y dim mismatch"), return ge::GRAPH_FAILED);
    }
    if (zShape != nullptr) {
        const gert::Shape& zs = zShape->GetStorageShape();
        OP_CHECK_IF(xs.GetDimNum() != zs.GetDimNum(),
                    OP_LOGE(context, "x and z rank mismatch"), return ge::GRAPH_FAILED);
        for (size_t i = 0; i < xs.GetDimNum(); ++i) {
            OP_CHECK_IF(xs.GetDim(i) != zs.GetDim(i),
                        OP_LOGE(context, "x and z dim mismatch"), return ge::GRAPH_FAILED);
        }
    }

    int64_t totalNum = xs.GetShapeSize();
    OP_CHECK_IF(totalNum < 0, OP_LOGE(context, "invalid totalNum"), return ge::GRAPH_FAILED);

    gert::TilingData* rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    LogaddexpTilingData* tiling = reinterpret_cast<LogaddexpTilingData*>(rawTilingData->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    if (totalNum == 0) {
        tiling->packedSmall = PackSmallMeta(0, 1, 128, 0);
        tiling->totalNum = 0;
        tiling->blockFactor = 1;
        tiling->fallbackCfg = 0;
        rawTilingData->SetDataSize(sizeof(uint64_t));
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(LOGADDEXP_TPL_SCH_MODE_1));
        return ge::GRAPH_SUCCESS;
    }

    LogaddexpPlan plan = PlanFp32(totalNum, ubSize, coreNum);

    tiling->packedSmall = plan.packedSmall;
    if (plan.packedSmall != 0ULL) {
        rawTilingData->SetDataSize(sizeof(uint64_t));
    } else {
        tiling->totalNum = static_cast<uint64_t>(totalNum);
        tiling->blockFactor = static_cast<uint64_t>(plan.blockFactor);
        tiling->fallbackCfg = plan.fallbackCfg;
        rawTilingData->SetDataSize(sizeof(LogaddexpTilingData));
    }
    context->SetBlockDim(static_cast<uint32_t>(plan.usedCores));
    ASCENDC_TPL_SEL_PARAM(context, plan.schMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogaddexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct LogaddexpCompileInfo {};

IMPL_OP_OPTILING(Logaddexp).Tiling(LogaddexpTilingFunc).TilingParse<LogaddexpCompileInfo>(TilingParseForLogaddexp);

}
