/**
 * @file    add_custom.h
 * @brief   add_custom 算子 Host 侧公共声明
 */
#ifndef ADD_CUSTOM_H
#define ADD_CUSTOM_H

#include "register/op_def_registry.h"

namespace optiling {

/**
 * @brief add_custom 算子 Tiling 函数
 *
 * @param context Tiling 上下文
 * @return ge::GRAPH_SUCCESS 成功，其他值失败
 */
ge::graphStatus AddCustomTilingFunc(gert::TilingContext *context);

}  // namespace optiling

#endif  // ADD_CUSTOM_H
