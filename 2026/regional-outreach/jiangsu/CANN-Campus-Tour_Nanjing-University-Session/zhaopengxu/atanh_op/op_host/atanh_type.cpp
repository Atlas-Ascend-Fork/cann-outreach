/**
 * @file atanh_type.cpp
 * @brief atanh 算子数据类型推断：输入输出均为 float16
 */
#include "operator/common/common.h"
#include "operator/data_type/data_type_base.h"

namespace operator {

ge::Status AtanhInferDataType(const TensorList<TensorDesc> &inputList, TensorList<TensorDesc> &outputList,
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
  if (inputDesc->GetDataTypeID() != ge::DT_FLOAT16) {
    GELOGE(0, "Atanh only supports float16 input, got dataType = %d.",
           static_cast<int>(inputDesc->GetDataTypeID()));
    return ge::GRAPH_FAILED;
  }
  outputDesc->SetDataTypeID(ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}

}  // namespace operator
