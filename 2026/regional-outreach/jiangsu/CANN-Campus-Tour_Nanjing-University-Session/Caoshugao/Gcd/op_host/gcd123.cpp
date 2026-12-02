/**
 * Copyright (c) 2026
 * Gcd123 算子 host 侧实现：
 *   1. OpDef 原型注册（2 输入 self/other，1 输出 out，float16，ND）
 *   2. InferShape  ：按 broadcast 规则推导输出形状
 *   3. InferDataType：输出 dtype 与 self 一致
 *   4. Tiling      ：切分输出元素、预计算两端 broadcast 步长
 */
#include <algorithm>
#include <cstdint>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "gcd123_tiling.h"

namespace {
// gcd123 的形状按 4 维处理，rank < 4 时在前面补 1
constexpr int32_t kDimNum = 4;
constexpr int64_t kInt32Max = 2147483647LL;

/**
 * @brief 把任意 rank(<=4) 的形状右对齐补齐成 4 维
 * @param[in]  shape  原始形状
 * @param[out] dimBuf 长度为 kDimNum 的数组，高位补 1
 * @return rank 合法（1~4）且每一维都 > 0 时返回 true
 */
bool PadShapeTo4d(const gert::Shape& shape, int32_t* dimBuf)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (rank > kDimNum) {
        return false;
    }
    const int64_t pad = kDimNum - rank;
    for (int32_t d = 0; d < kDimNum; ++d) {
        const int64_t axis = static_cast<int64_t>(d) - pad;
        dimBuf[d] = 1;
        if (axis >= 0) {
            const int64_t dimValue = shape.GetDim(static_cast<size_t>(axis));
            if (dimValue <= 0) {
                return false;
            }
            dimBuf[d] = static_cast<int32_t>(dimValue);
        }
    }
    return true;
}

/**
 * @brief 计算输入在「4 维输出形状」下的累加步长
 *
 * 例：outShape = [2,3,4,5]、inShape = [1,3,1,5]
 *     -> inDim = [1,3,1,5]，stride = [0, 5, 0, 1]（offset = c1*5 + c3）
 * 被广播的维度（输入长度 1）步长置 0，这样下标只取第 0 个元素。
 */
void CalcBroadcastStride(const int32_t* inDim, int32_t* stride)
{
    int32_t acc = 1;
    for (int32_t d = kDimNum - 1; d >= 0; --d) {
        stride[d] = (inDim[d] == 1) ? 0 : acc;
        acc *= inDim[d];
    }
}
}  // namespace

namespace ge {
/**
 * @brief 形状推导：按 numpy 的 broadcast 规则对齐右侧维度
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* selfShape = context->GetInputShape(0);
    const gert::Shape* otherShape = context->GetInputShape(1);
    gert::Shape* outShape = context->GetOutputShape(0);
    if ((selfShape == nullptr) || (otherShape == nullptr) || (outShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t selfRank = static_cast<int64_t>(selfShape->GetDimNum());
    const int64_t otherRank = static_cast<int64_t>(otherShape->GetDimNum());
    const int64_t outRank = std::max(selfRank, otherRank);
    if (outRank > kDimNum) {
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(static_cast<size_t>(outRank));
    for (int64_t i = 0; i < outRank; ++i) {
        const int64_t selfAxis = i - (outRank - selfRank);
        const int64_t otherAxis = i - (outRank - otherRank);
        const int64_t selfDim = (selfAxis >= 0) ? selfShape->GetDim(static_cast<size_t>(selfAxis)) : 1;
        const int64_t otherDim = (otherAxis >= 0) ? otherShape->GetDim(static_cast<size_t>(otherAxis)) : 1;
        // broadcast 约束：两者相等，或其中一个为 1
        if ((selfDim != otherDim) && (selfDim != 1) && (otherDim != 1)) {
            return ge::GRAPH_FAILED;
        }
        outShape->SetDim(static_cast<size_t>(i), std::max(selfDim, otherDim));
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 数据类型推导：out 与 self 一致（float16）
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType selfDtype = context->GetInputDataType(0);
    if (selfDtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, selfDtype);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace optiling {
/**
 * @brief Tiling：按 AI Core 均分输出元素，并把 broadcast 步长下发给 kernel
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* selfStorage = context->GetInputShape(0);
    const gert::StorageShape* otherStorage = context->GetInputShape(1);
    const gert::StorageShape* outStorage = context->GetOutputShape(0);
    if ((selfStorage == nullptr) || (otherStorage == nullptr) || (outStorage == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // ---- 1. 形状对齐到 4 维 + 计算 broadcast 步长 ----
    int32_t outDim[kDimNum] = {1, 1, 1, 1};
    int32_t selfDim[kDimNum] = {1, 1, 1, 1};
    int32_t otherDim[kDimNum] = {1, 1, 1, 1};
    if (!PadShapeTo4d(outStorage->GetStorageShape(), outDim) ||
        !PadShapeTo4d(selfStorage->GetStorageShape(), selfDim) ||
        !PadShapeTo4d(otherStorage->GetStorageShape(), otherDim)) {
        return ge::GRAPH_FAILED;
    }

    int32_t selfStride[kDimNum] = {0, 0, 0, 0};
    int32_t otherStride[kDimNum] = {0, 0, 0, 0};
    CalcBroadcastStride(selfDim, selfStride);
    CalcBroadcastStride(otherDim, otherStride);

    int64_t totalLength = 1;
    for (int32_t d = 0; d < kDimNum; ++d) {
        totalLength *= static_cast<int64_t>(outDim[d]);
    }
    if (totalLength > kInt32Max) {
        // kernel 侧用 int32 索引，超过 2G 元素先不支持
        return ge::GRAPH_FAILED;
    }

    // ---- 2. 平台信息：可用的 AIV 核数 + system workspace ----
    int32_t coreNum = 1;
    size_t* sysWorkspace = context->GetWorkspaceSizes(1);
    if (sysWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    sysWorkspace[0] = 0;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        const int32_t aivNum = static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
        if (aivNum > 0) {
            coreNum = aivNum;
        }
        sysWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    }

    // ---- 3. 多核切分：输出元素均分 ----
    int32_t blockLength = 0;
    int32_t usedCores = 1;
    if (totalLength > 0) {
        int64_t perCore = (totalLength + coreNum - 1) / coreNum;
        if (perCore > kInt32Max) {
            perCore = kInt32Max;
        }
        blockLength = static_cast<int32_t>(perCore);
        int64_t cores = (totalLength + blockLength - 1) / blockLength;
        if (cores > coreNum) {
            cores = coreNum;
        }
        usedCores = static_cast<int32_t>(cores);
    }

    // ---- 4. 写 tiling ----
    Gcd123TilingData tilingData;
    tilingData.set_outShape(outDim);
    tilingData.set_selfStride(selfStride);
    tilingData.set_otherStride(otherStride);
    tilingData.set_totalLength(static_cast<int32_t>(totalLength));
    tilingData.set_blockLength(blockLength);

    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData->GetCapacity() < tilingData.GetDataSize()) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    context->SetBlockDim(static_cast<uint32_t>(usedCores));
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
/**
 * @brief gcd123 算子原型
 *
 * 输入：self(float16, ND)  other(float16, ND)
 * 输出：out (float16, ND)
 * 形状：4 维 [N4,N3,N2,N1]，self/other 需满足 broadcast 关系，
 *       out.shape == broadcast(self.shape, other.shape)
 *
 * 注意：算子类型名采用 CANN 规范的驼峰命名 Gcd123，
 *       对应的 AscendC kernel 入口函数名（及编译产物名）为全小写 gcd123。
 */
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char* name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        // 只登记 Atlas A2 训练/推理系列（Ascend910B）。
        // 其它芯片请改成对应字符串：ascend310p / ascend910_93 ...
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Gcd123);
}  // namespace ops
