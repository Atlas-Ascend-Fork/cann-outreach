cmake_minimum_required(VERSION 3.16.0)
project(msop_build)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ========== 可通过命令行覆盖的变量 ==========
set(CANN_VERSION "" CACHE STRING "CANN 版本，如 8.0.RC1")
set(SOC_VERSION "Ascend910B4" CACHE STRING "昇腾芯片型号，如 Ascend910B1/B2/B3/B4、Ascend310P1 等")
set(OP_TYPE "AddCustom" CACHE STRING "算子注册名")

# ========== 源码目录 ==========
set(OPS_SRC ${CMAKE_CURRENT_SOURCE_DIR})
set(OP_HOST_DIR ${OPS_SRC}/op_host)
set(OP_KERNEL_DIR ${OPS_SRC}/op_kernel)
set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/build_out)

# ========== 依赖 CANN 环境变量 ==========
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
message(STATUS "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}")

# ========== op_kernel：使用 CCE 编译器（bisheng）编译 kernel ==========
file(GLOB KERNEL_SOURCES ${OP_KERNEL_DIR}/*.cpp)
add_library(opskernel SHARED ${KERNEL_SOURCES})
target_compile_options(opskernel
    PRIVATE
    -O2
    --cce-aicore-arch=$ENV{SOC_VERSION}
    -mllvm -cce-aicore-function-align
    -mllvm -cce-aicore-string-type=half=false
)
target_include_directories(opskernel
    PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${OP_HOST_DIR}
)

# ========== op_host：host 侧算子实现，编译为动态库 ==========
file(GLOB HOST_SOURCES ${OP_HOST_DIR}/*.cpp)
add_library(host_kernels SHARED ${HOST_SOURCES})
target_include_directories(host_kernels
    PRIVATE
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/graph
    ${ASCEND_HOME_PATH}/include/ge
    ${ASCEND_HOME_PATH}/include/exe_graph
    ${ASCEND_HOME_PATH}/include/register
    ${OP_HOST_DIR}
)
target_link_directories(host_kernels PRIVATE ${ASCEND_HOME_PATH}/lib64)
target_link_libraries(host_kernels PRIVATE -lascend_graph -ltiling -lgraph -lge_runner -lplatform)

# ========== 安装：组织为标准算子包目录结构 ==========
install(TARGETS host_kernels
        LIBRARY DESTINATION packages/ops/built-in/op_impl/ai_core/tbe/${OP_TYPE})
install(TARGETS opskernel
        LIBRARY DESTINATION packages/ops/built-in/op_impl/ai_core/tbe/${OP_TYPE})
install(DIRECTORY ${OP_KERNEL_DIR}/
        DESTINATION packages/ops/built-in/op_impl/ai_core/tbe/${OP_TYPE}/kernel)
install(FILES scripts/ops_ini/${OP_TYPE}.ini
        DESTINATION packages/ops/built-in/op_impl/ai_core/tbe/config)
