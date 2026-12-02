#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
namespace ops {
static ge::graphStatus InferShapeLeakyrelu(gert::InferShapeContext* context) {
 if (context==nullptr || context->GetInputShape(0)==nullptr || context->GetOutputShape(0)==nullptr) return ge::GRAPH_FAILED;
 *context->GetOutputShape(0)=*context->GetInputShape(0);
 return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Leakyrelu).InferShape(InferShapeLeakyrelu);
}
