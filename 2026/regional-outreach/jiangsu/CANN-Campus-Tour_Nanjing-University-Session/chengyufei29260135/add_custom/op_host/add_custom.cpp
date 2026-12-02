/*
 * add_custom 算子 Host 侧实现
 * 功能：z = x + y，逐元素加法
 * Shape: [N2, N1] 二维，dtype: float16，format: ND
 */
#include "add_custom_tiling.h"
#include "register/op_def_registry.h"

using namespace ge;

// 每个分块的元素个数（与 kernel 侧 BLOCK_LENGTH 一致）
static constexpr uint32_t BLOCK_SPLIT_NUM_ELEMS = 65536;

namespace ops {

class AddCustom : public OpDef {
 public:
  explicit AddCustom(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND});
    this->Input("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND});
    this->Output("z")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND});
    this->AICore()
        .SetTiling(optiling::TilingFunc)
        .AddConfig("ascend910b")
        .AddConfig("ascend910")
        .AddConfig("ascend310p");
  }

 private:
  static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    // 获取输入 x 的 shape，[N2, N1]
    const gert::Shape *xShape = context->GetInputShape(0);
    uint32_t N2 = xShape->GetDim(0);
    uint32_t N1 = xShape->GetDim(1);
    uint32_t totalLength = N2 * N1;

    // 与 Kernel 侧保持一致：float16 每个元素 2 字节，
    // UB 分块大小 128 * 1024 / 2 = 65536 个元素
    uint32_t tileNum = (totalLength + BLOCK_SPLIT_NUM_ELEMS - 1) / BLOCK_SPLIT_NUM_ELEMS;
    if (tileNum == 0) {
      tileNum = 1;
    }

    optiling::AddCustomTilingData tiling;
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(tileNum);

    context->SetBlockDim(1);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    return ge::GRAPH_SUCCESS;
  }
};
}  // namespace ops

namespace ge {
REGISTER_OP_DEF(AddCustom, ops::AddCustom);
}
