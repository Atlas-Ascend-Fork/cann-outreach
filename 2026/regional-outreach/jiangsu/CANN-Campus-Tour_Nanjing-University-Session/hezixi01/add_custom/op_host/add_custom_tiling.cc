/*
 * add_custom Tiling 实现入口
 */
#include "add_custom_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace optiling {

// 注册 Tiling 函数
static ge::graphStatus TilingFuncWrapper(gert::TilingContext *context) {
    return TilingFunc(context);
}

}  // namespace optiling

namespace ops {

IMPL_OP(add_custom).Tiling(optiling::TilingFuncWrapper);

}  // namespace ops