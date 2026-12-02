# 图侧解析器模块 (op_graph)
# 编译为共享库, 提供 shape / data type 推断函数,
# 函数名与 add_custom.tde 中 OpDynamicInfo 配置保持一致。
add_library(add_custom_op_graph SHARED
    add_custom.cpp
)

target_include_directories(add_custom_op_graph PRIVATE
    ${ASCEND_INCLUDE_PATH}
    ${CMAKE_BINARY_DIR}/op_host/op_def
)

target_link_libraries(add_custom_op_graph PRIVATE
    ${ASCEND_LIB_PATH}/libge_common_ops.so
)
