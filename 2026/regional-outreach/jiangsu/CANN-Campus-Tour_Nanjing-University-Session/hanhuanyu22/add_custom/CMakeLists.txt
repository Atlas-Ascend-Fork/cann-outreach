# add_custom 算子构建配置
cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径（build.sh 已 source 环境后可用 CANN_PACKAGE_PATH，也可手动指定）
if (NOT DEFINED CANN_PACKAGE_PATH)
    set(CANN_PACKAGE_PATH "${CMAKE_CURRENT_LIST_DIR}/../../../../..")
endif ()

message(STATUS "CANN_PACKAGE_PATH = ${CANN_PACKAGE_PATH}")

# 1. 编译 Kernel 侧（AI Core 程序）
add_executable(add_custom_kernel op_kernel/add_custom.cpp)
target_compile_options(add_custom_kernel PRIVATE
    -I${CANN_PACKAGE_PATH}/include
    --cce-aicore-arch=dav-m200
    -fno-strict-aliasing
)

# 2. 编译 Host 侧算子库（libadd_custom.so，含算子注册与 tiling 实现）
add_library(add_custom SHARED
    op_host/add_custom.cpp
)
target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/op_host
    ${CANN_PACKAGE_PATH}/include
    ${CANN_PACKAGE_PATH}/include/aicpu
    ${CANN_PACKAGE_PATH}/include/graph
    ${CANN_PACKAGE_PATH}/include/runtime
)
target_link_libraries(add_custom PRIVATE
    c_sec
    tiling_api
    register
    graph
    ascendcl
    platform
)

# 3. 安装：产出 op_kernel 二进制与 libadd_custom.so 到 output 目录
set(INSTALL_DIR "${CMAKE_INSTALL_PREFIX}")
install(TARGETS add_custom_kernel
        LIBRARY DESTINATION ${INSTALL_DIR}
        RUNTIME DESTINATION ${INSTALL_DIR})
install(FILES ${CMAKE_BINARY_DIR}/libadd_custom.so
        DESTINATION ${INSTALL_DIR} OPTIONAL)
