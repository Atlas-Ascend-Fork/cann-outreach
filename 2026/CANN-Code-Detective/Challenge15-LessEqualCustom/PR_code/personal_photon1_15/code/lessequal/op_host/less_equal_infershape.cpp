#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeLessEqual(gert::InferShapeContext* context) {
 if(context==nullptr || context->GetInputShape(0)==nullptr || context->GetInputShape(1)==nullptr || context->GetOutputShape(0)==nullptr) return ge::GRAPH_FAILED;
 const auto& a=*context->GetInputShape(0); const auto& b=*context->GetInputShape(1);
 if(a.GetDimNum()!=b.GetDimNum()) return ge::GRAPH_FAILED;
 for(size_t i=0;i<a.GetDimNum();++i) if(a.GetDim(i)!=b.GetDim(i)) return ge::GRAPH_FAILED;
 *context->GetOutputShape(0)=a; return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LessEqual).InferShape(InferShapeLessEqual);
}
