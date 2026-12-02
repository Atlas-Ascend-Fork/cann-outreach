#include <register_op_info.h>
#include <tiling/platform/platform.h>
#include <tiling/tiling_api.h>
#include "graph/ge_types.h"
#include "relu_tiling.h"

using namespace ge;
using namespace AscendC;

namespace {

constexpr uint32_t DIM_NUM_4D = 4;        // 输入为 4 维 shape [N4, N3, N2, N1]
constexpr uint32_t BLOCK_SIZE = 32;      // Ascend 平台一个 block 32 字节
constexpr uint32_t FP16_BYTE_SIZE = 2;   // float16 每元素 2 字节
constexpr uint32_t MAX_CORE_NUM = 48;    // 常见 AI Core 最大核数，实际以平台为准

class ReluTiling : public TilingBaseClass {
public:
    explicit ReluTiling(gert::TilingContext *context) : TilingBaseClass(context) {}

    ReluTiling() = delete;

    Status GetPlatformInfoForTiling() { return GRAPH_SUCCESS; }

    Status GetShapeInfo()
    {
        auto inputShape = context_->GetInputShape(0);
        auto outputShape = context_->GetOutputShape(0);
        if (inputShape == nullptr || outputShape == nullptr) {
            return GRAPH_FAILED;
        }

        // 校验为 4 维 shape
        auto shape = inputShape->GetStorageShape();
        if (shape.GetDimNum() != DIM_NUM_4D) {
            return GRAPH_FAILED;
        }

        // 计算总元素个数
        totalNum_ = shape.GetDim(0);
        for (uint32_t i = 1; i < DIM_NUM_4D; i++) {
            totalNum_ *= shape.GetDim(i);
        }
        return GRAPH_SUCCESS;
    }

    Status GetAttrsInfo() { return GRAPH_SUCCESS; }

    Status DoTiling()
    {
        auto platformInfo = platform_ascendc::PlatformAscendC(
            context_->GetPlatformInfo());
        uint32_t coreNum = platformInfo.GetCoreNumAic();
        coreNum = (coreNum == 0) ? MAX_CORE_NUM : coreNum;
        coreNum = coreNum > MAX_CORE_NUM ? MAX_CORE_NUM : coreNum;

        // float16: 一个 tile 内元素个数 = 32B / 2B = 16 的整数倍，按对齐取
        (void)(BLOCK_SIZE / FP16_BYTE_SIZE);

        // 核间划分
        if (totalNum_ <= coreNum) {
            formerNum_ = totalNum_;
            tailNum_ = 0;
            formerLength_ = 1;
            tailLength_ = 0;
        } else {
            formerNum_ = coreNum - 1;
            tailNum_ = 1;
            formerLength_ = totalNum_ / coreNum;
            tailLength_ = totalNum_ - formerLength_ * formerNum_;
        }

        // 核内循环划分（buffer 一次最多搬 tileLength_ 个元素）
        tileLength_ = formerLength_;
        loopCount_ = 1;

        return GRAPH_SUCCESS;
    }

    Status SetTilingInfo()
    {
        tilingData_.formerNum = formerNum_;
        tilingData_.tailNum = tailNum_;
        tilingData_.formerLength = formerLength_;
        tilingData_.tailLength = tailLength_;
        tilingData_.tileLength = tileLength_;
        tilingData_.loopCount = loopCount_;

        // 写入 TilingContext
        ReluTilingData *td = context_->GetTilingData<ReluTilingData>();
        if (td == nullptr) {
            return GRAPH_FAILED;
        }
        *td = tilingData_;

        context_->SetBlockDim(formerNum_ + tailNum_);
        context_->SetTilingKey(0);

        return GRAPH_SUCCESS;
    }

private:
    uint32_t totalNum_ = 0;
    uint32_t formerNum_ = 0;
    uint32_t tailNum_ = 0;
    uint32_t formerLength_ = 0;
    uint32_t tailLength_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t loopCount_ = 0;
    ReluTilingData tilingData_{};
};

} // namespace

namespace ge {
// 注册 tiling 实现
static ge::graphStatus TilingForRelu(gert::TilingContext *context)
{
    ReluTiling tiling(context);
    if (tiling.GetPlatformInfoForTiling() != GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (tiling.GetShapeInfo() != GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (tiling.GetAttrsInfo() != GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (tiling.DoTiling() != GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return tiling.SetTilingInfo();
}

// 注册算子推断与 tiling
IMPL_OP(Relu)
    .Tiling(TilingForRelu);
} // namespace ge
