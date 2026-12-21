# relu 算子构建配置
# 用于编译 Host 和 Kernel 侧代码

cmake_minimum_required(VERSION 3.16.0)

project(relu_op)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 Ascend C 编译器
find_program(ASCEND_C_COMPILER NAMES ccec PATHS ENV ASCEND_TOOLKIT_BASE)
find_program(ASCEND_CXX_COMPILER NAMES ccecc PATHS ENV ASCEND_TOOLKIT_BASE)

# 设置编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall")

# Host 侧源文件
set(HOST_SOURCES
    op_host/relu.cpp
    op_host/relu_tiling.cpp
)

# Kernel 侧源文件
set(KERNEL_SOURCES
    op_kernel/relu.cpp
)

# 创建 Host 库
add_library(relu_host SHARED ${HOST_SOURCES})
target_include_directories(relu_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_TOOLKIT_BASE}/include
    ${ASCEND_TOOLKIT_BASE}/include/external
)

# 创建 Kernel 库
add_library(relu_kernel SHARED ${KERNEL_SOURCES})
target_include_directories(relu_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_TOOLKIT_BASE}/include
)

# 设置输出目录
set_target_properties(relu_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

set_target_properties(relu_kernel PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

# 安装目标
install(TARGETS relu_host relu_kernel
    LIBRARY DESTINATION lib
)

# 打印构建信息
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER}")
message(STATUS "Ascend C compiler: ${ASCEND_C_COMPILER}")