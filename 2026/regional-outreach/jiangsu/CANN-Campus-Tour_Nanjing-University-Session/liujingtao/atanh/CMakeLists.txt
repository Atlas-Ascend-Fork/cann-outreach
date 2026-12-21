cmake_minimum_required(VERSION 3.16.0)

project(atanh_op)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 CANN 安装路径
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME $ENV{ASCEND_TOOLKIT_HOME})
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
endif()

message(STATUS "Ascend toolkit path: ${ASCEND_HOME}")

# 包含目录
include_directories(
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/acl
    ${ASCEND_HOME}/aarch64-linux/include
    op_host
    op_kernel
)

# 库目录
link_directories(
    ${ASCEND_HOME}/lib64
    ${ASCEND_HOME}/aarch64-linux/lib64
)

# 编译 Kernel（设备侧代码）
add_library(atanh_kernel SHARED
    op_kernel/atanh_kernel.cpp
)

target_compile_options(atanh_kernel PRIVATE
    -O2
    -std=c++17
    -D__ASCEND_PLATFORM__
)

# 编译 Host 侧代码
add_library(atanh_host SHARED
    op_host/atanh_host.cpp
    op_host/atanh_tiling.cpp
)

target_compile_options(atanh_host PRIVATE
    -O2
    -std=c++17
)

target_link_libraries(atanh_host
    acl
    ascendcl
    pthread
)

# 安装规则
install(TARGETS atanh_kernel atanh_host
    LIBRARY DESTINATION lib
)

# 设置 RPATH
set_target_properties(atanh_kernel atanh_host PROPERTIES
    INSTALL_RPATH "${ASCEND_HOME}/lib64"
    BUILD_RPATH "${ASCEND_HOME}/lib64"
)