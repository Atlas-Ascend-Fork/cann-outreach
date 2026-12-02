#include "register/op_def_register.h"

#include "add_custom.h"

namespace ge {

// 注册 add_custom 算子：shape 推导 + tiling 计算
REGISTER_OPERATOR(AddCustom,
                  INFER_SHAPE(AddCustomInferShape),
                  TILING(AddCustomTiling));

}  // namespace ge
