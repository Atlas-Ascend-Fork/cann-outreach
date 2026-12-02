#include "relu_op.h"
#include "register/register.h"
using namespace domi;

Status ReluInferShapeAndType(ge::Operator &op, ge::InferShapeContext *ctx) {
    auto x_shape = ctx->GetInputShape("x");
    ctx->SetOutputShape("y", x_shape);
    ctx->SetOutputDtype("y", ge::DT_FLOAT16);
    return SUCCESS;
}

Status ReluTiling(ge::Operator &op, ge::TilingContext *ctx) {
    auto x_shape = ctx->GetInputShape("x");
    uint64_t totalElem = 1;
    for (auto s : x_shape) {
        totalElem *= s;
    }
    ctx->SetTilingData("totalElem", totalElem);
    return SUCCESS;
}

REGISTER_OP("Relu")
.Input("x", ge::DT_FLOAT16)
.Output("y", ge::DT_FLOAT16)
.InferShapeAndTypeFunc(ReluInferShapeAndType)
.TilingFunc(ReluTiling)
.End();