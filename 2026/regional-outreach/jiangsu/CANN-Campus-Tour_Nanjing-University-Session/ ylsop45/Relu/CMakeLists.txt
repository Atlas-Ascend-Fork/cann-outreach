# Relu 算子工程构建配置
cmake_minimum_required(VERSION 3.12)
project(Relu)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Ascend CANN 包路径，可通过环境变量覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# Host 侧源码
file(GLOB_RECURSE HOST_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

# Kernel 侧源码
file(GLOB_RECURSE KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)

add_custom_target(Relu ALL
    COMMAND ${CMAKE_COMMAND} -E echo "Building Relu operator ..."
    SOURCES ${HOST_SRC_FILES} ${KERNEL_SRC_FILES}
)
