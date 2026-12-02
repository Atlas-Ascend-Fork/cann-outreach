#include "add_custom_tiling.h"
#include "register/op_def_registry.h"
#include <cstdint>
#include <limits>
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* ctx) {
  const auto& x = ctx->GetInputShape(0)->GetStorageShape();
  const auto& y = ctx->GetInputShape(1)->GetStorageShape();
  if (x.GetDimNum()!=2 || y.GetDimNum()!=2) return ge::GRAPH_FAILED;
  uint64_t n=1;
  for (size_t i=0;i<2;++i) {
    if(x.GetDim(i)<0 || x.GetDim(i)!=y.GetDim(i)) return ge::GRAPH_FAILED;
    if(x.GetDim(i)>0 && n>UINT32_MAX/static_cast<uint64_t>(x.GetDim(i))) return ge::GRAPH_FAILED;
    n*=static_cast<uint64_t>(x.GetDim(i));
  }
  AddCustomTilingData t; t.set_totalLength(static_cast<uint32_t>(n));
  ctx->SetBlockDim(1);
  t.SaveToBuffer(ctx->GetRawTilingData()->GetData(),ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(t.GetDataSize());
  ctx->GetWorkspaceSizes(1)[0]=0;
  return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x=ctx->GetInputShape(0); const auto* y=ctx->GetInputShape(1);
  if(x->GetDimNum()!=2 || y->GetDimNum()!=2) return GRAPH_FAILED;
  for(size_t i=0;i<2;++i)
    if(x->GetDim(i)>=0 && y->GetDim(i)>=0 && x->GetDim(i)!=y->GetDim(i)) return GRAPH_FAILED;
  *ctx->GetOutputShape(0)=*x; return GRAPH_SUCCESS;
}
static graphStatus InferType(gert::InferDataTypeContext* ctx) {
  ctx->SetOutputDataType(0,DT_FLOAT16); return GRAPH_SUCCESS;
}
}
namespace ops {
class AddCustom : public OpDef {
public:
  explicit AddCustom(const char* name):OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferType);
    this->AICore().SetTiling(optiling::Tiling);
    this->AICore().AddConfig("ascend910b");
  }
};
OP_ADD(AddCustom);
}
