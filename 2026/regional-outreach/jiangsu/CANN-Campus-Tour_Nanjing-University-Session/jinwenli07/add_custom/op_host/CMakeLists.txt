# =============================================================================
# add_custom Host 侧构建配置
#
# 编译 add_custom_tiling.cpp 与 add_custom.cc，生成 libadd_custom_host.so。
# 依赖 CANN 的 op_def / register 头文件与库。
# =============================================================================

set(ADD_CUSTOM_HOST_SRCS
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_tiling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cc
)

add_library(add_custom_host SHARED ${ADD_CUSTOM_HOST_SRCS})

# 头文件搜索路径：本目录（tiling 头文件）+ CANN include
target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME}/include
)

# 库搜索路径
target_link_directories(add_custom_host PRIVATE
    ${ASCEND_HOME}/lib64
)

# 链接 CANN 算子定义 / 注册相关库
target_link_libraries(add_custom_host PRIVATE
    op_def
    register
)

set_target_properties(add_custom_host PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "add_custom_host"
)
