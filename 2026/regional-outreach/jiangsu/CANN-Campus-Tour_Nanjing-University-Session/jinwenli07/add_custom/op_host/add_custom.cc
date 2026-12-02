/**
 * @file    add_custom.cc
 * @brief   add_custom 算子 Host 侧注册
 *
 * 职责：将算子 add_custom 与其 tiling 函数（ge::AddCustomTilingFunc）绑定，
 *       使 CANN 框架在执行该算子时调用我们实现的 tiling 逻辑。
 */
#include "register/op_def_registry.h"

#include "add_custom_tiling.h"

namespace ge {
// 前向声明 tiling 入口（实现在 add_custom_tiling.cpp）
bool AddCustomTilingFunc(const ge::HostContext &hostContext,
                         ge::TilingContext &tilingContext);
}  // namespace ge

// 注册算子 add_custom，并绑定其 tiling 函数
REGISTER_TILING("add_custom", ge::AddCustomTilingFunc);
