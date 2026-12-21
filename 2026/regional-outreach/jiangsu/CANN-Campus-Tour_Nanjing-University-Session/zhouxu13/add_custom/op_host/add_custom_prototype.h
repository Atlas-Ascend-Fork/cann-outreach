/**
 * add_custom 算子 Host 侧算子原型（Prototype）定义
 *
 * 声明算子的输入输出个数、类型约束与格式约束：
 *   - 输入：x、y，2 维 [N2, N1]，float16，ND 格式
 *   - 输出：z，2 维 [N2, N1]，float16，ND 格式
 */
#ifndef ADD_CUSTOM_PROTOTYPE_H_
#define ADD_CUSTOM_PROTOTYPE_H_

#include "register/op_kernel_fn.h"

namespace ascend {
namespace add_custom {

class AddCustomProto : public OpDefProtoBase {
public:
    AddCustomProto()
    {
        // 输入输出声明：名称、个数、是否可选、Shape/类型/格式约束
        // x、y 为必选输入，z 为必选输出；三者 Shape 与类型一致
        opDef.inputDefs = {
            {"x", ge, FORMAT_ND},
            {"y", ge, FORMAT_ND},
            {"z", ge, FORMAT_ND},
        };
        opDef.inputNum = 2;   // x、y
        opDef.outputNum = 1;  // z
        opDef.opImplMode = IMPL_MODE_NONE;
    }
};

} // namespace add_custom
} // namespace ascend

#endif // ADD_CUSTOM_PROTOTYPE_H_
