#include "add_custom.h"

namespace ge {

ge::Status AddCustomInferShape(SingleProcessorNode &node)
{
  // 获取输入 0（x）的描述
  const ge::TensorDesc *xDesc = nullptr;
  ge::Status status = node.GetInputDesc(0, &xDesc);
  if (status != ge::SUCCESS) {
    GE_LOG_WARNING("AddCustom InferShape: GetInputDesc(0) failed");
    return status;
  }

  // 校验：本算子仅支持 float16 + ND
  if (xDesc->GetDataType() != ge::DT_FLOAT16 || xDesc->GetFormat() != ge::FORMAT_ND) {
    GE_LOG_WARNING("AddCustom InferShape: only support float16 & ND, got dtype=%d, format=%d",
                   xDesc->GetDataType(), xDesc->GetFormat());
  }

  // 逐元素加：输出与输入 0 的 shape / dtype / format 保持一致
  ge::TensorDesc zDesc;
  zDesc.SetShape(xDesc->GetShape());
  zDesc.SetDataType(xDesc->GetDataType());
  zDesc.SetFormat(xDesc->GetFormat());
  return node.SetOutputDesc(0, &zDesc);
}

}  // namespace ge
