/**
 * add_custom 算子 host 侧 (CANN 8.x)
 * 包含: 形状/数据类型推断、tiling 计算、算子注册
 */
#include "operator_registry.h"
#include "register/op_def_registry.h"
#include "register/tiling_base.h"
#include "register/tiling_key_base.h"
#include "register/tilingdata_base.h"
#include "utils/log_util.h"
#include "add_custom_tiling.h"

namespace ge {
namespace ops {

namespace {
constexpr uint32_t EXPECT_DIM_NUM = 2;
}

Status AddCustomInferShape(const ge::GraphManager &graphManager, const ge::SingleInputContext &inputCtx,
                           ge::SingleOutputContext &outputCtx)
{
    const ge::Shape &xShape = inputCtx.InputDesc(0)->GetShape();
    auto zShape = outputCtx.GetOutputDesc(0)->GetShape();
    for (uint32_t i = 0; i < xShape.GetDimNum(); ++i) {
        zShape.SetDim(i, xShape.GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

Status AddCustomInferDataType(const ge::GraphManager &graphManager, const ge::SingleInputContext &inputCtx,
                              ge::SingleOutputContext &outputCtx)
{
    const ge::DataType &xDataType = inputCtx.InputDesc(0)->GetDataType();
    outputCtx.SetOutputDesc(0, xDataType);
    return ge::GRAPH_SUCCESS;
}

class AddCustomTilingData : public TilingData {
public:
    ADD_TILING_DATA_FIELD(add_custom::AddCustomTiling, tiling);
};

class AddCustomTilingKey : public TilingKey {
public:
    AddCustomTilingKey()
    {
        this->SetPrecisionType(ge::DT_FLOAT16);
    }
    std::string ToString() const override
    {
        return "AddCustomTilingKey";
    }
};

bool AddCustomComputeTiling(GeContext &geContext, TilingData *tiling)
{
    auto xDesc = geContext.GetContextDesc().GetTensorDesc("x");
    if (xDesc == nullptr) {
        GELOGE(0);
        return false;
    }
    auto yDesc = geContext.GetContextDesc().GetTensorDesc("y");
    if (yDesc == nullptr) {
        GELOGE(0);
        return false;
    }
    const ge::Shape &xShape = xDesc->GetShape();
    const ge::Shape &yShape = yDesc->GetShape();
    if (xShape.GetDimNum() != EXPECT_DIM_NUM || yShape.GetDimNum() != EXPECT_DIM_NUM) {
        GELOGE(0);
        return false;
    }

    auto tilingData = static_cast<AddCustomTilingData *>(tiling);
    auto *tilingParams = tilingData->GetTiling();
    const int64_t count = xShape.GetDim(0) * xShape.GetDim(1);
    tilingParams->count = count;
    tilingParams->blockCount = (count + add_custom::BLOCK_DIM - 1) / add_custom::BLOCK_DIM;
    const int64_t last = count % add_custom::BLOCK_DIM;
    tilingParams->lastBlockDim = (last == 0) ? add_custom::BLOCK_DIM : last;
    return true;
}

REGISTER_TILING_DATA(AddCustomTilingData, "AddCustom", TilingKeyList());
REGISTER_TILING(AddCustomTiling, "AddCustom", AddCustomComputeTiling);
REGISTER_TILING_KEY(AddCustomTilingKey, "AddCustom");
REGISTER_TILING_KEY_LIST(AddCustomTilingKeyList, "AddCustom", AddCustomTilingKey, TilingKeyList());

REGISTER_OP(AddCustom, Core<AscendC::AscendCTilingFunc, TilingKeyListType>)
    .InferShape(AddCustomInferShape)
    .InferDataType(AddCustomInferDataType)
    .Tiling(AddCustomTilingKeyList)
    .Register();

}  // namespace ops
}  // namespace ge
