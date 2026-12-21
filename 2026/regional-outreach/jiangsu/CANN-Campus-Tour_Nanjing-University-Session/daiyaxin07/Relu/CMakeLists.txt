cmake_minimum_required(VERSION 3.16)

project(AscendC_Relu LANGUAGES CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 CANN 安装路径
if(NOT DEFINED ASCEND_CANN_INSTALL_PATH)
    set(ASCEND_CANN_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "CANN 安装路径: ${ASCEND_CANN_INSTALL_PATH}")

# 设置头文件路径
include_directories(
    ${ASCEND_CANN_INSTALL_PATH}/include
    ${ASCEND_CANN_INSTALL_PATH}/include/acl
    ${CMAKE_SOURCE_DIR}
)

# 设置库文件路径
link_directories(
    ${ASCEND_CANN_INSTALL_PATH}/lib64
    ${ASCEND_CANN_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel
)

# 添加 Host 侧源文件
set(HOST_SOURCES
    op_host/op_api/relu.cpp
)

# 添加 Kernel 侧源文件
set(KERNEL_SOURCES
    op_kernel/relu_kernel.cpp
)

# 创建 Host 库
add_library(relu_host SHARED ${HOST_SOURCES})

target_link_libraries(relu_host
    acl_host
    ascendc
)

# 设置输出目录
set_target_properties(relu_host PROPERTIES
    OUTPUT_NAME "relu_host"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 创建 Kernel 库（编译为 .om 文件）
add_library(relu_kernel OBJECT ${KERNEL_SOURCES})

target_link_libraries(relu_kernel
    ascendc
)

# 设置输出目录
set_target_properties(relu_kernel PROPERTIES
    OUTPUT_NAME "relu_kernel"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/kernel"
)

# 安装规则
install(TARGETS relu_host relu_kernel
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

message(STATUS "构建配置完成")