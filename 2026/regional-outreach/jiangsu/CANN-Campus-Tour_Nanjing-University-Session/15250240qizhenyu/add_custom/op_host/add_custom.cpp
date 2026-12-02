// ---------------------------------------------------------------------------
// add_custom.cpp
//
// Host-side shape inference for the AddCustom operator.
//
// AddCustom is element-wise, so the output carries the same 2-D [N2, N1]
// shape as the inputs. Both inputs are required to match.
// ---------------------------------------------------------------------------
#include <cstdint>
#include <vector>

#include "register/op_def.h"

/**
 * @brief Infer the output shape of AddCustom.
 *
 * @param inputs Input shapes (inputs[0] = x, inputs[1] = y).
 * @return The output shape, identical to the input shape (2-D [N2, N1]).
 */
gert::Shape AddCustomInferShape(const std::vector<gert::Shape> &inputs) {
  const size_t kInputNum = 2;
  if (inputs.size() != kInputNum) {
    return gert::Shape();
  }

  // x and y must share the same 2-D shape for an element-wise add.
  const auto &dimsX = inputs[0].GetDims();
  const auto &dimsY = inputs[1].GetDims();
  if (dimsX.size() != 2 || dimsX != dimsY) {
    return gert::Shape();
  }

  // Output shape equals the input shape.
  return inputs[0];
}
