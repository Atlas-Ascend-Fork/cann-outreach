# add_custom 算子工程构建配置
cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (${CMAKE_SYSTEM_NAME} STREQUAL "Linux")
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
endif ()

# CANN 软件包路径与 SoC 类型，可由命令行 -D 覆盖，也可由 build.sh 传入
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    message(STATUS "ASCEND_CANN_PACKAGE_PATH 未指定，默认: ${ASCEND_CANN_PACKAGE_PATH}")
endif ()
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1")
    message(STATUS "SOC_VERSION 未指定，默认: ${SOC_VERSION}")
endif ()

# 引入 CANN 提供的 Ascend C 编译接口（ascendc_library_add 等）
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/cmake/ascendc.cmake)

file(GLOB KERNEL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
file(GLOB HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# ---------------- Device 侧：生成算子 kernel 二进制 ----------------
ascendc_library_add(add_custom ${KERNEL_SOURCES})
ascendc_library_target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
ascendc_library_install(add_custom)

# ---------------- Host 侧：生成算子原型与 tiling 库 ----------------
add_library(cust_op_proto SHARED ${HOST_SOURCES})
target_include_directories(cust_op_proto PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_libraries(cust_op_proto PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libop_proto.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libtiling_api.so
)

install(TARGETS cust_op_proto LIBRARY DESTINATION .)
