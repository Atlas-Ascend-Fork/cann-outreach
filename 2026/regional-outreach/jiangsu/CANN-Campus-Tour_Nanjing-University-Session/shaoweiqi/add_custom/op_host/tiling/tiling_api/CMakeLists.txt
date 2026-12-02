# tiling_api 模块
# 编译为共享库, 提供 tiling::AddCustomTilingFunc 函数,
# 函数名与 add_custom.tde 中 OpDynamicInfo 的 Tiling 配置一致。
add_library(add_custom_tiling SHARED
    tiling_api/add_custom_tiling.cpp
)

target_include_directories(add_custom_tiling PRIVATE
    ${ASCEND_INCLUDE_PATH}
    ${CMAKE_BINARY_DIR}/op_host/op_def
)

target_link_libraries(add_custom_tiling PRIVATE
    ${ASCEND_LIB_PATH}/libtiling_base.so
)
