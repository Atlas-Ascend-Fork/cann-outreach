# atanh 算子工程 CMake 配置
# 依赖 CANN Toolkit（需先 source setenv.sh 环境脚本）
cmake_minimum_required(VERSION 3.16)
project(atanh)

set(CMAKE_CXX_STANDARD 14)

# CANN 路径由环境变量 ASCEND_HOME_PATH 提供，默认取 /usr/local/Ascend/ascend-toolkit/latest
if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(CANN_ROOT ${ASCEND_HOME_PATH})
set(OP_TARGET atanh)

# ---- host 侧源文件 ----
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
# ---- kernel 侧源文件 ----
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

# 引入 CANN 提供的 cmake 模块（ascendc_library 等）
list(APPEND CMAKE_MODULE_PATH ${CANN_ROOT}/compiler/cmake)
list(APPEND CMAKE_MODULE_PATH ${CANN_ROOT}/ascendc/cmake)

include(cmake_build_lib)          # CANN 内置模块
include(ascendc)                  # 提供 ascendc_library

# 编译 kernel 侧为设备库（自动按 soc_version 交叉编译）
ascendc_library(${OP_TARGET}_kernel SHARED
    ${OP_KERNEL_SRC}
)

# 编译 host 侧算子注册与 tiling 实现
add_library(${OP_TARGET}_host SHARED
    ${OP_HOST_SRC}
)
target_include_directories(${OP_TARGET}_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/graph
    ${CANN_ROOT}/include/ge
    ${CANN_ROOT}/include/tiling
    ${CANN_ROOT}/ascendc/ops/built-in/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_directories(${OP_TARGET}_host PRIVATE
    ${CANN_ROOT}/lib64
    ${CANN_ROOT}/lib64/stub
)
target_link_libraries(${OP_TARGET}_host PRIVATE
    graph
    register
    ascend_hal
    tiling_api
    c_sec
)

# kernel 库随 host 库一并安装
install(TARGETS ${OP_TARGET}_host ${OP_TARGET}_kernel
    LIBRARY DESTINATION op/built-in/lib
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    DESTINATION op/built-in/include
    FILES_MATCHING PATTERN "*.h"
)
