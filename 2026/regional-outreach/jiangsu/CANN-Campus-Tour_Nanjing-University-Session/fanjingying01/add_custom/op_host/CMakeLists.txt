# =============================================================================
# op_host —— add_custom Host 侧构建配置
#
# 产物：libadd_custom_host.so（算子原型 + tiling 计算）
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OP_NAME "add_custom")

# CANN 工具链路径（由根 CMakeLists 传入，此处兜底）
if(NOT DEFINED CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

# ---------------------------------------------------------------------------
# 源文件
# ---------------------------------------------------------------------------
set(SRC_FILES
    add_custom.cpp
)

add_library(${OP_NAME}_host SHARED ${SRC_FILES})

target_include_directories(${OP_NAME}_host PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CANN_PACKAGE_PATH}/include"
)

target_link_directories(${OP_NAME}_host PRIVATE
    "${CANN_PACKAGE_PATH}/lib64"
)

target_link_libraries(${OP_NAME}_host PRIVATE
    libge_base_ops
    libge_ir_op_host
)

# ---------------------------------------------------------------------------
# 输出目录：工程根下 output/
# ---------------------------------------------------------------------------
set_target_properties(${OP_NAME}_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../output"
)
