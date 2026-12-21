cmake_minimum_required(VERSION 3.16)
project(add_custom_op VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 安装路径，可通过环境变量 ASCEND_HOME 或 CMAKE 参数指定
if(NOT DEFINED ASCEND_HOME)
    if(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME $ENV{ASCEND_HOME})
    else()
        set(ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()

message(STATUS "ASCEND_HOME: ${ASCEND_HOME}")

# Ascend C 编译器路径
set(ASCENDC_COMPILER ${ASCEND_HOME}/compiler/ccec_compiler/bin/ccec)
set(ASCENDC_INCLUDE ${ASCEND_HOME}/compiler/include)
set(ASCENDC_LIB ${ASCEND_HOME}/compiler/lib)

# 算子框架头文件路径（acl headers）
set(ACL_INCLUDE ${ASCEND_HOME}/include)
set(ACL_LIB ${ASCEND_HOME}/lib64)

# Kernel 源文件
file(GLOB KERNEL_SOURCES op_kernel/*.cpp)

# Host 源文件
file(GLOB HOST_SOURCES op_host/*.cpp)

# 构建 Kernel 动态库（设备侧算子）
add_library(add_custom_kernel SHARED ${KERNEL_SOURCES})
target_include_directories(add_custom_kernel PRIVATE
    ${ASCENDC_INCLUDE}
    ${ACL_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_link_directories(add_custom_kernel PRIVATE
    ${ASCENDC_LIB}
    ${ACL_LIB}
)
target_link_libraries(add_custom_kernel
    acl
    c_sec
    platform
)

# 设置输出目录
set_target_properties(add_custom_kernel PROPERTIES
    OUTPUT_NAME "add_custom"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

# 安装规则
install(TARGETS add_custom_kernel
    LIBRARY DESTINATION lib
)