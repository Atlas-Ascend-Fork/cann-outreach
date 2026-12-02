# ============================================================================
# op_host 子工程：构建 Host 侧算子库（Tiling 函数与算子注册）
# 产物：${OP_HOST_OUTPUT_DIR}/libadd_custom_ophost.so
# ============================================================================

set(OP_HOST_LIB_NAME add_custom_ophost)

add_library(${OP_HOST_LIB_NAME} SHARED
    add_custom.cpp
)

# 头文件搜索路径：
#   - CANN 工具包 include（register/、tiling/ 等框架头文件）
#   - 当前目录（add_custom_tiling.h）
target_include_directories(${OP_HOST_LIB_NAME} PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# 输出目录（由顶层 CMakeLists.txt 定义）
set_target_properties(${OP_HOST_LIB_NAME} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${OP_HOST_OUTPUT_DIR}
)
