# add_custom 算子 CPU 侧调试构建（需 CANN toolkit 环境， source set_env.sh）
cmake_minimum_required(VERSION 3.12)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)

# Ascend C CPU Debug 模式编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14 -DASCENDC_CPU_DEBUG")

# 按实际 CANN 安装路径调整
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
set(HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

include_directories(
    ${KERNEL_SRC}
    ${HOST_SRC}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/runtime
)

link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

add_executable(add_custom
    ${KERNEL_SRC}/main.cpp
    ${KERNEL_SRC}/add_custom.cpp
)

target_link_libraries(add_custom PRIVATE ascendcl)
