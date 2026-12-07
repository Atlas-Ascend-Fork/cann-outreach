#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShapeSoftmax(gert::InferShapeContext* c){
 if(!c || !c->GetInputShape(0) || !c->GetOutputShape(0))return ge::GRAPH_FAILED;
 *c->GetOutputShape(0)=*c->GetInputShape(0);return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Softmax).InferShape(InferShapeSoftmax);
}
