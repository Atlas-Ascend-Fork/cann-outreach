  /*!
   * \file logaddexp_infershape.cpp
   * \brief Logaddexp 算子形状推导实现
   */

  #include "register/op_impl_registry.h"
  #include "exe_graph/runtime/infer_shape_context.h"

  using namespace ge;

  namespace ops {

  static ge::graphStatus InferShapeLogaddexp(gert::InferShapeContext* context)
  {
      const gert::Shape* x_shape = context->GetInputShape(0);
      const gert::Shape* y_shape = context->GetInputShape(1);
      gert::Shape* z_shape = context->GetOutputShape(0);
      if (x_shape == nullptr || y_shape == nullptr || z_shape == nullptr) {
          return ge::GRAPH_FAILED;
      }
      // x、y 不做广播，输出与输入同 shape
      *z_shape = *x_shape;
      return ge::GRAPH_SUCCESS;
  }

  IMPL_OP_INFERSHAPE(Logaddexp).InferShape(InferShapeLogaddexp);

  } // namespace ops