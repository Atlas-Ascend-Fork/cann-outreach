cmake_minimum_required(VERSION 3.16)
project(add_custom_op LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 环境路径
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(ASCEND_INC ${ASCEND_HOME}/include)
set(ASCEND_LIB ${ASCEND_HOME}/lib64)

# 编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -std=c++17 -D__linux__")

# Kernel 源文件
file(GLOB KERNEL_SOURCES op_kernel/*.cpp)

# Host 源文件
file(GLOB HOST_SOURCES op_host/*.cpp)

# 构建 Kernel 动态库（Ascend C 编译由 build.sh 中的 msopst 完成，此处仅做语法检查）
add_library(add_custom_kernel SHARED ${KERNEL_SOURCES})
target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_INC}
    ${ASCEND_INC}/kernel
    ${ASCEND_INC}/runtime
)
target_link_directories(add_custom_kernel PRIVATE ${ASCEND_LIB})
set_target_properties(add_custom_kernel PROPERTIES OUTPUT_NAME "add_custom_kernel")

# 构建 Host 动态库
add_library(add_custom_host SHARED ${HOST_SOURCES})
target_include_directories(add_custom_host PRIVATE
    ${ASCEND_INC}
    ${ASCEND_INC}/framework
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_directories(add_custom_host PRIVATE ${ASCEND_LIB})
set_target_properties(add_custom_host PROPERTIES OUTPUT_NAME "add_custom_host")

# 安装目标
install(TARGETS add_custom_kernel add_custom_host
    LIBRARY DESTINATION lib
)