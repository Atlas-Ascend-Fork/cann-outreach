#include "gcd123_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

constexpr uint32_t DIM_NUM = 4;
constexpr uint32_t USED_CORE_NUM = 8;      // 使用的最大核数
constexpr uint32_t BLOCK_SIZE = 256;       // 每核一次循环处理的 fp16 元素数（对齐 128 的倍数）

/**
 * Gcd123 算子 tiling 实现：
 * 1. 校验输入输出个数与数据类型、格式；
 * 2. 校验 self/other 均为 4 维且满足 broadcast 关系；
 * 3. 计算广播后的输出 shape，并写回 out 的描述；
 * 4. 按输出元素总数做均匀多核切分。
 */
class Gcd123Tiling : public TilingBaseClass {
public:
    Gcd123Tiling() = default;
    ~Gcd123Tiling() override = default;

    ge::graphStatus GetShapeAttrsInfo() override { return ge::GRAPH_SUCCESS; }

    ge::graphStatus GetWorkspaceSize() override {
        workspaceSize_ = 0;
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetTilingData(TilingData &tiling) {
        Gcd123TilingData data;
        data.set_totalNum(totalNum_);
        data.set_blockNum(blockNum_);
        data.set_blockTail(blockTail_);
        for (uint32_t i = 0; i < DIM_NUM; i++) {
            data.set_selfShape(i, selfShape_[i]);
            data.set_otherShape(i, otherShape_[i]);
            data.set_outShape(i, outShape_[i]);
        }
        tiling.SetData(data.GetData(), data.GetSize());
        return ge::GRAPH_SUCCESS;
    }

protected:
    ge::graphStatus DoOpTiling() override {
        auto selfDesc = context_->GetInputDesc(0);
        auto otherDesc = context_->GetInputDesc(1);
        auto outDesc = context_->GetOutputDesc(0);
        auto selfShape = context_->GetInputShape(0);
        auto otherShape = context_->GetInputShape(1);
        auto outShapePtr = context_->GetOutputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(context_, selfDesc);
        OP_CHECK_NULL_WITH_CONTEXT(context_, otherDesc);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outDesc);
        OP_CHECK_NULL_WITH_CONTEXT(context_, selfShape);
        OP_CHECK_NULL_WITH_CONTEXT(context_, otherShape);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outShapePtr);

        // 数据类型校验：仅支持 float16
        OP_CHECK_IF(selfDesc->GetDataType() != ge::DT_FLOAT16 || otherDesc->GetDataType() != ge::DT_FLOAT16 ||
                        outDesc->GetDataType() != ge::DT_FLOAT16,
            OP_LOGE(context_->GetNodeName(), "Gcd123 only supports float16, but input/output dtype is not float16."),
            return ge::GRAPH_FAILED);
        // 格式校验：仅支持 ND
        OP_CHECK_IF(selfDesc->GetFormat() != ge::FORMAT_ND || otherDesc->GetFormat() != ge::FORMAT_ND,
            OP_LOGE(context_->GetNodeName(), "Gcd123 only supports ND format."),
            return ge::GRAPH_FAILED);

        const gert::Shape &s = selfShape->GetStorageShape();
        const gert::Shape &o = otherShape->GetStorageShape();
        // 4 维校验
        OP_CHECK_IF(s.GetDimNum() != DIM_NUM || o.GetDimNum() != DIM_NUM,
            OP_LOGE(context_->GetNodeName(),
                    "Gcd123 requires 4D inputs, self dim=%zu, other dim=%zu.", s.GetDimNum(), o.GetDimNum()),
            return ge::GRAPH_FAILED);

        // broadcast 关系校验：每一维相等或其中一方为 1，输出取较大者
        gert::Shape result;
        result.SetDimNum(DIM_NUM);
        totalNum_ = 1;
        for (uint32_t i = 0; i < DIM_NUM; i++) {
            uint64_t ds = s.GetDim(i);
            uint64_t do_ = o.GetDim(i);
            OP_CHECK_IF(ds != do_ && ds != 1 && do_ != 1,
                OP_LOGE(context_->GetNodeName(),
                        "Shapes are not broadcastable at dim %u: self=%llu, other=%llu.", i,
                        static_cast<uint64_t>(ds), static_cast<uint64_t>(do_)),
                return ge::GRAPH_FAILED);
            uint64_t dim = ds > do_ ? ds : do_;
            result.SetDim(i, dim);
            selfShape_[i] = ds;
            otherShape_[i] = do_;
            outShape_[i] = dim;
            totalNum_ *= dim;
        }
        outShapePtr->SetOriginShape(result);
        outShapePtr->SetStorageShape(result);

        // 多核切分：blockNum 个核各处理 blockTail_ 个元素，其余核不参与
        blockNum_ = totalNum_ < USED_CORE_NUM ? static_cast<uint32_t>(totalNum_) : USED_CORE_NUM;
        if (blockNum_ == 0) {
            blockNum_ = 1;
        }
        blockTail_ = static_cast<uint32_t>((totalNum_ + blockNum_ - 1) / blockNum_);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoTilingData(TilingData *tiling) override {
        return GetTilingData(*tiling);
    }

private:
    uint64_t totalNum_ = 0;
    uint64_t selfShape_[DIM_NUM] = {1, 1, 1, 1};
    uint64_t otherShape_[DIM_NUM] = {1, 1, 1, 1};
    uint64_t outShape_[DIM_NUM] = {1, 1, 1, 1};
    uint32_t blockNum_ = 1;
    uint32_t blockTail_ = 0;
};

}  // namespace optiling

namespace ge {
static ge::graphStatus Gcd123TilingFunc(gert::TilingParseContext *context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Gcd123)
    .Tiling(optiling::Gcd123Tiling)
    .TilingParse<Gcd123TilingFunc>();
}  // namespace ge
