/*!
 * \file silu_infershape.cpp
 * \brief Silu 算子形状推导实现
 *
 * 注：InferShapeSilu 的实现与 IMPL_OP_INFERSHAPE 注册已统一移至 silu_tiling.cpp。
 * CANN 9.0.0 链接阶段 IMPL_OP_INFERSHAPE 与 IMPL_OP_OPTILING 会生成同名符号
 * op_impl_register_optiling_Silu，两文件分别注册会导致 multiple definition 链接错误，
 * 故注册统一放在 silu_tiling.cpp 一个翻译单元内。本文件保留为空占位以符合
 * op_host/CMakeLists.txt 的 *_infershape.cpp 通配收集。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {
// 形状推导实现见 silu_tiling.cpp 中的 InferShapeSilu
} // namespace ops