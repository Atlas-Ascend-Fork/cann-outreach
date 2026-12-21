/**
 * add_custom 算子 Host 侧入口：算子信息库注册 + TilingFunc 绑定
 *
 * 编译为 Host 侧算子库（.so），由构建脚本与 Kernel 侧 binary 一起打包，
 * 供 Ascend CANN 运行时加载调度。
 */
#include "add_custom_tiling.h"
#include "register/op_kernel_fn.h"
#include "register/op_registry.h"
#include "register/tilingfunc_base.h"

namespace ascend {
namespace add_custom {

// 算子信息库注册：声明算子名称、输入输出、tiling 函数与 Kernel 入口的绑定关系
REGISTER_OP_ADD_CUSTOM(AddCustom, "AddCustom")
    .Input("x")
    .Input("y")
    .Output("z")
    .SetTilingFunc("AddCustomTilingFunc")
    .SetKernel("add_custom")
    .SetOpImplMode(IMPL_MODE_NONE);

} // namespace add_custom
} // namespace ascend
