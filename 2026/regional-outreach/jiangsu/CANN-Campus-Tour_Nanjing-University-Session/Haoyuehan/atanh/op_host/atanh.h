// atanh 算子 Host 侧定义
// 算子功能: y = atanh(x)（逐元素反双曲正切）
// 输入: x  float16, 4D [N4, N3, N2, N1], ND
// 输出: y  float16, 4D [N4, N3, N2, N1], ND
#ifndef OP_HOST_ATANH_H
#define OP_HOST_ATANH_H

#include "register/op_def_registry.h"

namespace ge {

// atanh 算子定义（Graph 侧）
class Atanh : public OpDef {
 public:
  explicit Atanh(const char *name);
  ~Atanh() override = default;

  // 推断输出 shape: 与输入 x 一致
  Status InferShape(SheetInferShapeContext *context) const override;

  // 推断输出 dtype: float16
  Status InferDataType(SheetInferDataTypeContext *context) const override;
};

}  // namespace ge

#endif  // OP_HOST_ATANH_H
