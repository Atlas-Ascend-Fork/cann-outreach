cmake_minimum_required(VERSION 3.16)

project(add_custom LANGUAGES CXX)

# Ascend C 工具链路径（根据实际环境修改）
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_HOME $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(ASCEND_CMAKE_DIR ${ASCEND_HOME}/aarch64-linux/cmake)
list(APPEND CMAKE_MODULE_PATH ${ASCEND_CMAKE_DIR})

# 查找 Ascend C 编译工具
find_program(ASCEND_C_COMPILER ascendc PATHS ${ASCEND_HOME}/aarch64-linux/toolchain/usr/bin NO_DEFAULT_PATH)
if(NOT ASCEND_C_COMPILER)
    message(FATAL_ERROR "ascendc compiler not found. Set ASCEND_TOOLKIT_HOME or install Ascend toolkit.")
endif()

# 算子基本信息
set(OP_NAME add_custom)
set(OP_VERSION 1.0)

# 源码文件
set(KERNEL_SRC ${CMAKE_SOURCE_DIR}/op_kernel/${OP_NAME}.cpp)
set(HOST_SRC ${CMAKE_SOURCE_DIR}/op_host/${OP_NAME}_tiling.cpp)
set(HOST_IMPL ${CMAKE_SOURCE_DIR}/op_host/${OP_NAME}_impl.cpp)

# Kernel 编译（设备侧）
add_library(${OP_NAME}_kernel OBJECT ${KERNEL_SRC})
set_target_properties(${OP_NAME}_kernel PROPERTIES
    COMPILE_FLAGS "-O2 -std=c++17 --npu-arch=davinci-asc910b2"
)

# Host 编译
add_executable(${OP_NAME}_host ${HOST_SRC} ${HOST_IMPL})
target_link_libraries(${OP_NAME}_host acl)

# 安装规则
install(TARGETS ${OP_NAME}_host DESTINATION bin)