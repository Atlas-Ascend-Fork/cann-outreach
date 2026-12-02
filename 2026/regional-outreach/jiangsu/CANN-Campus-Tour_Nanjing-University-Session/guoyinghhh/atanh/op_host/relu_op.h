#ifndef RELU_OP_H
#define RELU_OP_H
#include "register/register.h"

namespace domi {
Status ReluInferShapeAndType(ge::Operator &op, ge::InferShapeContext *ctx);
Status ReluTiling(ge::Operator &op, ge::TilingContext *ctx);
}
#endif