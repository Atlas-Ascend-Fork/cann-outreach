/**
 * Gcd123 算子 Host 侧实现
 *
 * 包含三部分（对应 CANN 工程化算子开发的用户扩展点）：
 *   1. namespace optiling：TilingFunc —— 计算多核切分参数并写入 TilingData；
 *   2. namespace ge：InferShape / InferDataType —— 算子入图时的 shape/dtype 推导；
 *      其中 InferShape 实现 self/other 两个 4 维输入的 Broadcast 推导，
 *      输出 out 的 shape 为广播后的 shape；
 *   3. namespace ops：Gcd123 算子原型定义与注册（OpDef + OP_ADD）。
 */
#include <cstdint>

#include "../op_kernel/gcd123_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
namespace {

// 本算子使用的 AIV 核数。
// 8 为各系列（A2/A3/310/200I）均支持的保守值；在核数更多的芯片上
// （如 Atlas A2 训练系列，AIV 核数 48）可上调该值以提升吞吐。
constexpr uint32_t MAX_BLOCKS = 8;

// 每个 tile 的元素个数：2048 * 2B = 4KB，三个 queue 双缓冲共 24KB，
// 远小于单核 UB（256KB）
constexpr uint32_t TILE_LENGTH = 2048;

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // 输出 shape 为两个输入广播后的 shape，总元素个数从输出 shape 读取
    const uint64_t totalLength64 =
        context->GetOutputShape(0)->GetOriginShape().GetShapeSize();
    if (totalLength64 == 0 || totalLength64 > UINT32_MAX) {
        // 空张量或动态 shape 导致大小未知，本实现按失败处理
        return ge::GRAPH_FAILED;
    }
    const uint32_t totalLength = static_cast<uint32_t>(totalLength64);

    // 启动核数：不超过数据量，避免小数据时启动空核
    const uint32_t blockDim = (totalLength < MAX_BLOCKS) ? totalLength : MAX_BLOCKS;
    context->SetSimdNumBlocks(blockDim);

    Gcd123TilingData *tiling = context->GetTilingData<Gcd123TilingData>();
    tiling->totalLength = totalLength;
    tiling->blockBaseLen = totalLength / blockDim;
    tiling->blockRemainder = totalLength % blockDim;
    tiling->tileLength = TILE_LENGTH;

    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;  // 本算子不需要额外的 GM workspace
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
namespace {

// 逐维广播：维度相等直接取该维；一侧为 1 取另一侧；-1 表示动态未知维度，
// 未知维度解析为对侧已知维度，两侧均未知则保持 -1
bool BroadcastDim(int64_t dim1, int64_t dim2, int64_t &outDim)
{
    if (dim1 == dim2) {
        outDim = dim1;
        return true;
    }
    if (dim1 == -1 || dim2 == -1) {
        outDim = (dim1 == -1) ? dim2 : dim1;
        return true;
    }
    if (dim1 == 1) {
        outDim = dim2;
        return true;
    }
    if (dim2 == 1) {
        outDim = dim1;
        return true;
    }
    return false;
}

}  // namespace

// 输出 shape = broadcast(self, other)：右侧对齐，低维输入左侧补 1
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *selfShape = context->GetInputShape(0);
    const gert::Shape *otherShape = context->GetInputShape(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int32_t selfRank = selfShape->GetDimNum();
    const int32_t otherRank = otherShape->GetDimNum();
    const int32_t rank = (selfRank > otherRank) ? selfRank : otherRank;
    if (rank <= 0) {
        return ge::GRAPH_FAILED;
    }

    // 输出 shape 在框架侧不保证已初始化，先设维数再逐维写入
    outShape->SetDimNum(rank);
    for (int32_t i = 0; i < rank; ++i) {
        const int64_t selfDim = (i < selfRank) ? selfShape->GetDim(i) : 1;
        const int64_t otherDim = (i < otherRank) ? otherShape->GetDim(i) : 1;
        int64_t outDim = 0;
        if (!BroadcastDim(selfDim, otherDim, outDim)) {
            // 两输入 shape 不满足 Broadcast 关系，推导失败
            return ge::GRAPH_FAILED;
        }
        outShape->SetDim(i, outDim);
    }
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class Gcd123 : public OpDef {
public:
    explicit Gcd123(const char *name) : OpDef(name)
    {
        this->Input("self")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("other")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // 入图场景的 shape/dtype 推导（单算子 API 调用场景不依赖，保留不影响）
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");  // 请替换为实际 AI 处理器 soc_version，
                                       // 并与 CMakePresets.json 的 ASCEND_COMPUTE_UNIT 保持一致
    }
};
OP_ADD(Gcd123);
}  // namespace ops
