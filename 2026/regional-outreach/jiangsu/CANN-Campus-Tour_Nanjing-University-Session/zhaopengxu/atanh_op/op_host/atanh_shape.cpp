/**
 * @file atanh_shape.cpp
 * @brief atanh 算子 shape 推断：输出 shape 与输入一致，4 维 [N4, N3, N2, N1]，ND
 */
#include "operator/common/common.h"
#include "operator/shape/shape_infer_base.h"

namespace operator {

ge::Status AtanhInferShape(const TensorList<TensorDesc> &inputList, TensorList<TensorDesc> &outputList,
                           std::map<std::string, int32_t> &extraParams) {
  if (inputList.size() != 1 || outputList.size() != 1) {
    GELOGE(0, "Atanh expects 1 input and 1 output, got %zu in / %zu out.", inputList.size(), outputList.size());
    return ge::GRAPH_FAILED;
  }
  const auto &inputDesc = inputList[0];
  auto &outputDesc = outputList[0];
  if (inputDesc == nullptr || outputDesc == nullptr) {
    GELOGE(0, "Atanh input or output desc is null.");
    return ge::GRAPH_FAILED;
  }
  if (inputDesc->GetDimNum() != 4) {
    GELOGE(0, "Atanh only supports 4D input [N4, N3, N2, N1], got %d dims.", inputDesc->GetDimNum());
    return ge::GRAPH_FAILED;
  }
  for (int32_t i = 0; i < 4; ++i) {
    if (inputDesc->GetDim(i) <= 0) {
      GELOGE(0, "Atanh does not support dynamic or non-positive dim, dim[%d] = %ld.", i,
             static_cast<long>(inputDesc->GetDim(i)));
      return ge::GRAPH_FAILED;
    }
  }
  if (inputDesc->GetFormat() != ge::FORMAT_ND) {
    GELOGE(0, "Atanh only supports ND format, got format = %d.", static_cast<int>(inputDesc->GetFormat()));
    return ge::GRAPH_FAILED;
  }
  outputDesc->SetDim(inputDesc->GetDim());
  outputDesc->SetFormat(ge::FORMAT_ND);
  return ge::GRAPH_SUCCESS;
}

}  // namespace operator
