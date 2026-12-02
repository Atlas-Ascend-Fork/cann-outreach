# op_api 模块 (torch 扩展入口)
# 编译为共享库, 提供 PyTorch 可调用的 add_custom 算子接口。
add_library(add_custom_op_api SHARED
    add_custom.cpp
)

target_include_directories(add_custom_op_api PRIVATE
    ${ASCEND_INCLUDE_PATH}
    ${CMAKE_BINARY_DIR}/op_host/op_def
)

target_link_libraries(add_custom_op_api PRIVATE
    ${TORCH_LIBRARIES}
    ${ASCEND_LIB_PATH}/libge_common_ops.so
)
