/**
 * @file gcd123.cpp
 * @brief Gcd123 算子 Host 侧实现：算子原型注册 + Shape/Dtype 推导 + Tiling。
 *
 * 算子语义
 * --------
 *   输入 self、other：float16、ND、4 维 [N4, N3, N2, N1]，满足 broadcast 关系；
 *   输出 out        ：float16、ND，shape = broadcast(self, other)。
 *
 *     out[i] = gcd(round(|self[i]|), round(|other[i]|))
 *
 *     gcd(a, b) = |a|                 (b == 0)
 *               = gcd(b, a mod b)     (b != 0)
 *     gcd(0, 0) = 0
 *
 *   round 为"四舍五入到最近整数（.5 远离零）"。输入为非负整数且 <= 65504 时结果精确。
 *
 * 文件结构
 * --------
 *   1. 匿名命名空间：broadcast / stride / 对齐等纯函数与编译期常量
 *   2. optiling::TilingFunc         ：计算并下发 tiling
 *   3. ge::InferShape/InferDataType ：图模式下推导输出描述
 *   4. ops::Gcd123                  ：OpDef 原型注册
 */
#include <cstdint>

#include "register/op_def_registry.h"

#include "gcd123_tiling.h"

namespace {

// ---------------- 编译期常量（须与 op_kernel/gcd123.cpp 保持一致） ----------------

// AI Core 物理核数上限。真实核数在 TilingFunc 中由平台信息查询，失败时回退到该值。
constexpr uint32_t kMaxCoreNum = 48;

// 单 tile 的元素数上限。Kernel 侧每个元素需 UB 预算 24 字节（见 kernel 头注释），
// 24 * 2048 = 48KB，在 192KB 预算内留足余量。
constexpr uint32_t kTileElemsMax = 2048;

// 向量 GCD 通用路径的最大迭代次数。欧几里得算法迭代次数上界约 4.785*log10(max)+1.67，
// max = 65504 时约 25 次；取 60 次留安全余量，实际循环会因指数收敛提前退出。
constexpr uint32_t kMaxIter = 60;

// GM 标量写/向量搬运的最小对齐粒度（32 个 float16 = 64B = 一行 DataCache）。
// 多核切分与 tile 行首均按此对齐，避免两个核向同一 64B 行写入而互相覆盖。
constexpr uint32_t kAlignElems = 32;

// 本算子不需要 GM workspace。
constexpr size_t kWorkspaceSize = 0;

// ---------------- broadcast / stride 工具 ----------------

/**
 * 按 broadcast 规则合并两个 4 维 shape。
 * 该维：两者相等 -> 取该值；其一为 1 -> 取另一个；均不为 1 且不等 -> 不可广播。
 * 动态维（-1）取已知的一侧，便于动态 shape 场景下的图编译。
 * @return true 表示可广播，out 被填充。
 */
inline bool BroadcastShape(const int64_t a[4], const int64_t b[4], int64_t out[4])
{
    for (int32_t d = 0; d < 4; ++d) {
        if (a[d] == b[d]) {
            out[d] = a[d];
        } else if (a[d] < 0 || b[d] < 0) {
            out[d] = (a[d] < 0) ? b[d] : a[d]; // 动态维：取已知值
        } else if (a[d] == 1) {
            out[d] = b[d];
        } else if (b[d] == 1) {
            out[d] = a[d];
        } else {
            return false;
        }
    }
    return true;
}

/**
 * 计算 4 维行主序有效 stride：被广播的维（长度 1）置 0，其余为该输入的连续 stride。
 * 例：self = [1, 3, 4, 1] -> stride = [0, 4, 1, 0]。
 */
inline void StaticStrides(const int64_t n[4], uint32_t s[4])
{
    uint64_t acc = 1;
    for (int32_t d = 3; d >= 0; --d) {
        s[d] = (n[d] == 1) ? 0U : static_cast<uint32_t>(acc);
        acc *= static_cast<uint64_t>(n[d]);
    }
}

} // namespace

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // ---------------- 1. 取 shape 并校验 ----------------
    const gert::StorageShape *selfStorage = context->GetInputShape(0);
    const gert::StorageShape *otherStorage = context->GetInputShape(1);
    if (selfStorage == nullptr || otherStorage == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 使用 OriginShape，兼容 ND 输入（StorageShape 与 OriginShape 一致）
    const gert::Shape &selfShape = selfStorage->GetOriginShape();
    const gert::Shape &otherShape = otherStorage->GetOriginShape();
    if (selfShape.GetDimNum() != 4 || otherShape.GetDimNum() != 4) {
        return ge::GRAPH_FAILED; // 仅支持 4 维
    }

    int64_t selfDim[4];
    int64_t otherDim[4];
    int64_t outDim[4];
    for (int32_t d = 0; d < 4; ++d) {
        selfDim[d] = selfShape.GetDim(d);
        otherDim[d] = otherShape.GetDim(d);
    }
    if (!BroadcastShape(selfDim, otherDim, outDim)) {
        return ge::GRAPH_FAILED; // 不满足 broadcast 关系
    }
    for (int32_t d = 0; d < 4; ++d) {
        if (outDim[d] <= 0) {
            return ge::GRAPH_FAILED; // tiling 阶段要求静态 shape
        }
    }

    const uint64_t outer = static_cast<uint64_t>(outDim[0]) * static_cast<uint64_t>(outDim[1]) *
                           static_cast<uint64_t>(outDim[2]);
    const uint64_t n1 = static_cast<uint64_t>(outDim[3]);
    // 最内维不超过单 tile 预算；常规广播用例的 N1 远小于该上限
    if (outer == 0 || n1 == 0 || n1 > kTileElemsMax) {
        return ge::GRAPH_FAILED;
    }

    Gcd123TilingData tiling;

    // ---------------- 2. 多核切分（以行为单位） ----------------
    uint32_t coreNum = kMaxCoreNum;
    int32_t platformCoreNum = context->GetPlatformInfo().GetCoreNumByType(
        context->GetPlatformInfo().GetCurSocType());
    if (platformCoreNum > 0 && platformCoreNum < static_cast<int32_t>(kMaxCoreNum)) {
        coreNum = static_cast<uint32_t>(platformCoreNum);
    }

    // 先按元素均分，再折算成"32 元素对齐"的行数，最后按行数回收空闲核。
    // 对齐的原因：每核首个元素的输出地址必须是 64B 对齐，否则相邻核会写同一
    // DataCache 行（GM 标量写按 64B 回写），造成数据丢失。
    const uint64_t elemsPerCore = (outer * n1 + coreNum - 1) / coreNum;
    uint64_t rowsPerCore = (elemsPerCore + n1 - 1) / n1;
    rowsPerCore = (rowsPerCore + kAlignElems - 1) / kAlignElems * kAlignElems;
    uint64_t usedCoreNum = (outer + rowsPerCore - 1) / rowsPerCore;
    if (usedCoreNum < 1) {
        usedCoreNum = 1; // 行数少于对齐粒度时只用 1 个核
    }
    coreNum = static_cast<uint32_t>(usedCoreNum);

    // ---------------- 3. UB 切块 ----------------
    const uint32_t tileRows = kTileElemsMax / static_cast<uint32_t>(n1);
    const uint32_t tileElems = tileRows * static_cast<uint32_t>(n1);

    // ---------------- 4. 填充 tiling ----------------
    tiling.set_coreNum(coreNum);
    tiling.set_rowsPerCore(static_cast<uint32_t>(rowsPerCore));

    tiling.set_outN4(static_cast<uint32_t>(outDim[0]));
    tiling.set_outN3(static_cast<uint32_t>(outDim[1]));
    tiling.set_outN2(static_cast<uint32_t>(outDim[2]));
    tiling.set_outN1(static_cast<uint32_t>(n1));
    tiling.set_outOuter(static_cast<uint32_t>(outer));

    uint32_t selfStride[4];
    uint32_t otherStride[4];
    StaticStrides(selfDim, selfStride);
    StaticStrides(otherDim, otherStride);
    tiling.set_selfS4(selfStride[0]);
    tiling.set_selfS3(selfStride[1]);
    tiling.set_selfS2(selfStride[2]);
    tiling.set_selfS1(selfStride[3]);
    tiling.set_otherS4(otherStride[0]);
    tiling.set_otherS3(otherStride[1]);
    tiling.set_otherS2(otherStride[2]);
    tiling.set_otherS1(otherStride[3]);

    tiling.set_selfN1(static_cast<uint32_t>(selfDim[3]));
    tiling.set_otherN1(static_cast<uint32_t>(otherDim[3]));

    tiling.set_tileRows(tileRows);
    tiling.set_tileElems(tileElems);

    tiling.set_maxIter(kMaxIter);

    // ---------------- 5. 下发 ----------------
    context->SetBlockDim(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = kWorkspaceSize;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

/**
 * 输出 shape 推导：out = broadcast(self, other)。
 * 两个输入不满足 broadcast 关系时返回失败，图编译期即可暴露错误。
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (selfShape->GetDimNum() != 4 || otherShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    int64_t selfDim[4];
    int64_t otherDim[4];
    int64_t outDim[4];
    for (int32_t d = 0; d < 4; ++d) {
        selfDim[d] = selfShape->GetDim(d);
        otherDim[d] = otherShape->GetDim(d);
    }
    if (!BroadcastShape(selfDim, otherDim, outDim)) {
        return ge::GRAPH_FAILED;
    }

    outShape->SetDimNum(4);
    for (int32_t d = 0; d < 4; ++d) {
        outShape->SetDim(d, outDim[d]);
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * 输出 dtype 推导：out 与 self 一致（float16）。
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

/**
 * Gcd123 算子原型定义。
 *
 *   输入：self  float16 / ND / REQUIRED
 *         other float16 / ND / REQUIRED
 *   输出：out   float16 / ND / REQUIRED，shape = broadcast(self, other)
 *
 * 未使用 Output().Follow()：out 的 shape 同时取决于两个输入，不能用简单的
 * "跟随某个输入"表达，必须由 InferShape 显式推导。
 */
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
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

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b")
            .AddConfig("ascend910_93")
            .AddConfig("ascend310p")
            .AddConfig("ascend310b");
    }
};

OP_ADD(Gcd123);

} // namespace ops
