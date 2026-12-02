#include "register/op_def_registry.h"
#include "tiling/platform/platform.h"
#include "gcd123_tiling.h"

using namespace ge;

namespace {
constexpr uint32_t DIM_NUM = 4;  // 固定 4 维 [N4, N3, N2, N1]

// 广播后的输出 shape：逐维取 max（dim=1 的维度可广播到任意正整数）
graphStatus ComputeBroadcastShape(const gert::Shape &selfShape,
                                  const gert::Shape &otherShape,
                                  gert::Shape &outShape) {
  if (selfShape->GetDimNum() != DIM_NUM || otherShape->GetDimNum() != DIM_NUM) {
    return ge::GRAPH_FAILED;
  }
  for (uint32_t i = 0; i < DIM_NUM; ++i) {
    uint32_t s = selfShape->GetDim(i);
    uint32_t o = otherShape->GetDim(i);
    if (s == 0 || o == 0 || (s != o && s != 1 && o != 1)) {
      return ge::GRAPH_FAILED;
    }
    outShape.AppendDim(s > o ? s : o);
  }
  return ge::GRAPH_SUCCESS;
}

// 形状推理：out 的 shape = self 与 other 广播后的 shape
graphStatus InferShapeFunc(gert::InferShapeContext *context) {
  const gert::Shape *selfShape = context->GetInputShape(0);
  const gert::Shape *otherShape = context->GetInputShape(1);
  gert::Shape *outShape = context->GetOutputShape(0);
  if (selfShape == nullptr || otherShape == nullptr || outShape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return ComputeBroadcastShape(*selfShape, *otherShape, *outShape);
}

// tiling：计算广播 shape 与各维访问步长，下发 kernel
graphStatus Gcd123TilingFunc(gert::TilingContext *context) {
  Gcd123TilingData tilingData;
  const gert::StorageShape *selfShape = context->GetInputShape(0);
  const gert::StorageShape *otherShape = context->GetInputShape(1);
  if (selfShape == nullptr || otherShape == nullptr) {
    return ge::GRAPH_FAILED;
  }

  gert::Shape outShape;
  if (ComputeBroadcastShape(selfShape->GetOriginShape(),
                            otherShape->GetOriginShape(), outShape) !=
      ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  uint32_t selfShapeArr[DIM_NUM] = {1, 1, 1, 1};
  uint32_t otherShapeArr[DIM_NUM] = {1, 1, 1, 1};
  uint32_t outShapeArr[DIM_NUM] = {1, 1, 1, 1};
  uint32_t totalLen = 1;
  for (uint32_t i = 0; i < DIM_NUM; ++i) {
    selfShapeArr[i] = selfShape->GetOriginShape().GetDim(i);
    otherShapeArr[i] = otherShape->GetOriginShape().GetDim(i);
    outShapeArr[i] = outShape.GetDim(i);
    totalLen *= outShapeArr[i];
  }

  // 广播访问步长：该维参与广播（源维度为 1 且输出维度 > 1）则步长为 0，
  // 否则为其后所有源维度的乘积
  auto calcStride = [](const uint32_t *shape, const uint32_t *outS,
                       uint32_t *stride) {
    uint32_t acc = 1;
    for (int32_t i = DIM_NUM - 1; i >= 0; --i) {
      stride[i] = (shape[i] == 1 && outS[i] != 1) ? 0 : acc;
      acc *= shape[i];
    }
  };
  uint32_t selfStride[DIM_NUM] = {0};
  uint32_t otherStride[DIM_NUM] = {0};
  calcStride(selfShapeArr, outShapeArr, selfStride);
  calcStride(otherShapeArr, outShapeArr, otherStride);

  tilingData.set_totalLen(totalLen);
  for (uint32_t i = 0; i < DIM_NUM; ++i) {
    tilingData.set_selfShape(i, selfShapeArr[i]);
    tilingData.set_otherShape(i, otherShapeArr[i]);
    tilingData.set_selfStride(i, selfStride[i]);
    tilingData.set_otherStride(i, otherStride[i]);
    tilingData.set_outShape(i, outShapeArr[i]);
  }

  context->SetBlockDim(8);
  tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                          context->GetRawTilingData()->GetCapacity());
  return ge::GRAPH_SUCCESS;
}
}  // namespace

// 注册算子：形状推理 + tiling 函数
IMPL_OP(Gcd123).InferShape(InferShapeFunc).Tiling(Gcd123TilingFunc);

namespace ops {
class Gcd123 : public OpDef {
 public:
  explicit Gcd123(const char *name) : OpDef(name) {
    this->Input("self")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .AutoContiguous();
    this->Input("other")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND})
        .AutoContiguous();
    this->Output("out")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND});
  }
};

OP_ADD(Gcd123);
}  // namespace ops
