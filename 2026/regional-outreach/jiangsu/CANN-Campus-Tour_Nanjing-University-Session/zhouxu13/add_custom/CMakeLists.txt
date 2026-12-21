# add_custom 算子工程构建配置
#
# 由 build.sh 调用，依赖 CANN 安装包环境：
#   - ASCEND_TOOLKIT_HOME / ASCEND_HOME_PATH：CANN 安装路径（ascend-toolkit）
#   - 编译工具链：ccec（Kernel 侧编译器）、ascendc（算子编译驱动）
#
# 用法（一般由 build.sh 自动完成）：
#   mkdir build && cd build
#   cmake .. -DASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME}
#   make

cmake_minimum_required(VERSION 3.16.0)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 安装路径：优先使用命令行传入，其次读环境变量
if(NOT DEFINED ASCEND_TOOLKIT_HOME)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_TOOLKIT_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_TOOLKIT_HOME "$ENV{ASCEND_HOME_PATH}/ascend-toolkit/latest")
    else()
        message(FATAL_ERROR "ASCEND_TOOLKIT_HOME not set; please install CANN and set the environment.")
    endif()
endif()
message(STATUS "Using ASCEND_TOOLKIT_HOME: ${ASCEND_TOOLKIT_HOME}")

set(CANN_INCLUDE_DIR "${ASCEND_TOOLKIT_HOME}/include")
if(NOT EXISTS "${CANN_INCLUDE_DIR}")
    message(FATAL_ERROR "CANN include dir not found: ${CANN_INCLUDE_DIR}")
endif()

# 算子名称与输出目录
set(ADD_CUSTOM_OP_NAME "add_custom")
set(ADD_CUSTOM_OUTPUT_DIR "${CMAKE_BINARY_DIR}/out")
file(MAKE_DIRECTORY "${ADD_CUSTOM_OUTPUT_DIR}")

# ---------- Kernel 侧：编译为 AI Core 单核 binary（.o） ----------
set(ADD_CUSTOM_KERNEL_SRC
    "${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cpp"
)

add_custom_command(
    OUTPUT "${ADD_CUSTOM_OUTPUT_DIR}/${ADD_CUSTOM_OP_NAME}.o"
    COMMAND ascendc
        --op_name=${ADD_CUSTOM_OP_NAME}
        --op_impl=single
        --kernel_file=${ADD_CUSTOM_KERNEL_SRC}
        --include_dir=${CMAKE_SOURCE_DIR}/op_kernel
        --include_dir=${CANN_INCLUDE_DIR}
        --out_dir=${ADD_CUSTOM_OUTPUT_DIR}
    DEPENDS ${ADD_CUSTOM_KERNEL_SRC}
            "${CMAKE_SOURCE_DIR}/op_kernel/add_custom.h"
            "${CMAKE_SOURCE_DIR}/op_kernel/add_custom_tiling.h"
    COMMENT "compile add_custom kernel binary"
)

# ---------- Host 侧：编译为算子 Host 库（.so） ----------
set(ADD_CUSTOM_HOST_SRC
    "${CMAKE_SOURCE_DIR}/op_host/add_custom.cpp"
    "${CMAKE_SOURCE_DIR}/op_host/add_custom_tiling.cpp"
)

add_library(add_custom_host SHARED ${ADD_CUSTOM_HOST_SRC})
target_include_directories(add_custom_host PRIVATE
    "${CMAKE_SOURCE_DIR}/op_host"
    "${CANN_INCLUDE_DIR}"
)
set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom_host"
    LIBRARY_OUTPUT_DIRECTORY "${ADD_CUSTOM_OUTPUT_DIR}"
)

# ---------- 打包：binary + host 库 ----------
add_custom_target(add_custom ALL
    DEPENDS "${ADD_CUSTOM_OUTPUT_DIR}/${ADD_CUSTOM_OP_NAME}.o" add_custom_host
    COMMENT "add_custom build finished: ${ADD_CUSTOM_OUTPUT_DIR}"
)
