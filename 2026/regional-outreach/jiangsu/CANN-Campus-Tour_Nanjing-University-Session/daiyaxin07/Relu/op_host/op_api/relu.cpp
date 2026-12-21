#include "op_host/op_api/relu.h"
#include "inc/register/operator_register.h"
#include "register/op_kernel_register.h"
#include "acl/acl_base.h"

using namespace AscendC;

namespace opbuild {

// 算子名称
const std::string OP_NAME = "Relu";
// 算子版本
const int OP_VERSION = 0;

// 输入输出数量
constexpr int INPUT_NUM = 1;
constexpr int OUTPUT_NUM = 1;

// 支持的数据类型
std::vector<op::OpDataType> supportedDataTypes = {
    op::DT_FLOAT16
};

// 支持的格式
std::vector<op::OpFormat> supportedFormats = {
    op::ND
};

// 算子原型注册
REG_OP(RELu)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .REQUIRED_ATTR("mode", String)
    .END_OP();

// 算子信息库注册
REG_OP_INFO("Relu", OP_NAME, OP_VERSION)
    .INPUT_DESC("x", "float16")
    .OUTPUT_DESC("y", "float16")
    .ATTR("mode", "mode")
    .END_OP_INFO();

} // namespace opbuild