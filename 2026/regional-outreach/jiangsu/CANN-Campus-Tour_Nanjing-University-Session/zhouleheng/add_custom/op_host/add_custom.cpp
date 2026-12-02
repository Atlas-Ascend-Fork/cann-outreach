/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现：算子原型注册、Shape/Dtype 推导、Tiling 计算。
 *
 * 功能：对两个输入张量做逐元素加法，数学表达式为 z = x + y。
 * 输入：x、y 均为 2 维 shape [N2, N1]、数据类型 float16、数据格式 ND 的张量。
 * 输出：z 与输入同 shape、同 dtype。
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

// 工程内自带的轻量日志，避免额外依赖算子日志组件
#define ADD_CUSTOM_LOGE(fmt, ...)                                              \
    do {                                                                       \
        (void)printf("[add_custom][ERROR] %s:%d " fmt "\n", __FUNCTION__,      \
                     __LINE__, ##__VA_ARGS__);                                 \
    } while (0)

namespace {

constexpr uint32_t kShapeDim = 2U;        // 本算子只支持 2 维张量
constexpr uint32_t kAlignNum = 16U;       // float16 下 32B / 2B = 16 个元素
constexpr uint32_t kBufferNum = 2U;       // 与 Kernel 侧 TQue 深度保持一致（双缓冲）
constexpr uint64_t kMaxTileElem = 8192U;  // 单次向量计算处理的元素上限

inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return (value + align - 1U) / align * align;
}

inline uint64_t AlignDown(uint64_t value, uint64_t align)
{
    return value / align * align;
}

inline uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return (value + divisor - 1U) / divisor;
}

}  // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ------------------------- 1. 形状合法性校验 -------------------------
    const gert::StorageShape *xStorageShape = context->GetInputShape(0);
    const gert::StorageShape *yStorageShape = context->GetInputShape(1);
    if ((xStorageShape == nullptr) || (yStorageShape == nullptr)) {
        ADD_CUSTOM_LOGE("输入 shape 为空");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape &xShape = xStorageShape->GetOriginShape();
    const gert::Shape &yShape = yStorageShape->GetOriginShape();
    if ((xShape.GetDimNum() != kShapeDim) || (yShape.GetDimNum() != kShapeDim)) {
        ADD_CUSTOM_LOGE("仅支持 2 维张量，实际 x 为 %zu 维、y 为 %zu 维",
                        xShape.GetDimNum(), yShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < kShapeDim; ++i) {
        if (xShape.GetDim(i) != yShape.GetDim(i)) {
            ADD_CUSTOM_LOGE("x 与 y 第 %u 维长度不一致：%ld 与 %ld", i,
                            xShape.GetDim(i), yShape.GetDim(i));
            return ge::GRAPH_FAILED;
        }
    }

    const int64_t n2 = xShape.GetDim(0);
    const int64_t n1 = xShape.GetDim(1);
    if ((n2 < 0) || (n1 < 0)) {
        ADD_CUSTOM_LOGE("不支持负维度：N2=%ld，N1=%ld", n2, n1);
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalLength = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    // 预留对齐余量，保证 perCoreLength 不会越过 uint32 上限
    if (totalLength > (UINT32_MAX - kAlignNum)) {
        ADD_CUSTOM_LOGE("元素总数 %lu 过大，超出算子支持范围", totalLength);
        return ge::GRAPH_FAILED;
    }

    // ------------------------- 2. Tiling 计算 -------------------------
    uint32_t blockDim = 1U;
    uint32_t perCoreLength = 0U;
    uint32_t tileLength = 0U;
    uint32_t tileNum = 0U;

    if (totalLength > 0U) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());

        uint32_t coreNum = platform.GetCoreNumAiv();
        if (coreNum == 0U) {
            coreNum = platform.GetCoreNum();
        }
        if (coreNum == 0U) {
            coreNum = 1U;
        }

        uint64_t ubSize = 0U;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

        // 每核至少处理 kAlignNum 个元素：shape 很小时不铺满所有 AI Core，减少空转
        const uint64_t alignedBlocks = CeilDiv(totalLength, kAlignNum);
        const uint64_t coreLimit = static_cast<uint64_t>(coreNum);
        const uint64_t blockNum = (alignedBlocks < coreLimit) ? alignedBlocks : coreLimit;
        blockDim = static_cast<uint32_t>(blockNum);  // totalLength > 0 时必然大于 0

        // 向上取整后再对齐，保证 blockDim * perCoreLength >= totalLength
        uint64_t perCore = AlignUp(CeilDiv(totalLength, blockNum), kAlignNum);

        // 单次循环的元素上限：同时受 UB 容量（3 个队列 x 双缓冲 x 2B）与向量指令约束
        uint64_t tileCap = kMaxTileElem;
        if (ubSize > 0U) {
            const uint64_t ubCap =
                AlignDown(ubSize / (3U * kBufferNum * sizeof(uint16_t)), kAlignNum);
            if ((ubCap > 0U) && (ubCap < tileCap)) {
                tileCap = ubCap;
            }
        }
        if (tileCap < kAlignNum) {
            tileCap = kAlignNum;
        }

        uint64_t tile = (perCore < tileCap) ? perCore : tileCap;
        tile = AlignDown(tile, kAlignNum);
        if (tile == 0U) {
            tile = kAlignNum;
        }
        const uint64_t tiles = CeilDiv(perCore, tile);

        perCoreLength = static_cast<uint32_t>(perCore);
        tileLength = static_cast<uint32_t>(tile);
        tileNum = static_cast<uint32_t>(tiles);
    }

    // ------------------------- 3. 写入 tiling 数据 -------------------------
    AddCustomTilingData tiling;
    tiling.set_totalLength(static_cast<uint32_t>(totalLength));
    tiling.set_perCoreLength(perCoreLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);

    gert::RawTilingData *rawTiling = context->GetRawTilingData();
    if ((rawTiling == nullptr) || (rawTiling->GetData() == nullptr)) {
        ADD_CUSTOM_LOGE("获取 tiling buffer 失败");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());

    context->SetBlockDim(blockDim);

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        ADD_CUSTOM_LOGE("获取 workspace size 失败");
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = 0U;  // 逐元素加法不需要额外 workspace

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddCustom).Tiling(TilingFunc);

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *yShape = context->GetInputShape(1);
    gert::Shape *zShape = context->GetOutputShape(0);
    if ((xShape == nullptr) || (yShape == nullptr) || (zShape == nullptr)) {
        ADD_CUSTOM_LOGE("InferShape 入参或出参为空");
        return ge::GRAPH_FAILED;
    }

    if ((xShape->GetDimNum() != kShapeDim) || (yShape->GetDimNum() != kShapeDim)) {
        ADD_CUSTOM_LOGE("InferShape 仅支持 2 维张量");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0U; i < kShapeDim; ++i) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            ADD_CUSTOM_LOGE("InferShape 校验失败：x 与 y 形状不一致");
            return ge::GRAPH_FAILED;
        }
    }

    // 逐元素加法：输出 shape 与输入完全一致
    *zShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType xDataType = context->GetInputDataType(0);
    const ge::DataType yDataType = context->GetInputDataType(1);
    if (xDataType != yDataType) {
        ADD_CUSTOM_LOGE("x 与 y 数据类型不一致");
        return ge::GRAPH_FAILED;
    }

    // 输出 dtype 与输入保持一致
    context->SetOutputDataType(0, xDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AddCustom : public OpDef {
public:
    explicit AddCustom(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("z")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(AddCustom);

}  // namespace ops
