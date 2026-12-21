# add_custom 算子工程构建配置
#
# 使用方式（也可通过 build.sh 一键构建）：
#   mkdir build && cd build
#   cmake ../
#   make add_custom_host
#
# 依赖环境变量：
#   ASCEND_TOOLKIT_HOME  CANN 工具套件安装根目录（必需）
#   ASCEND_TOOLKIT_TOOLCHAIN  交叉编译工具链目录（必需，可选独立变量，
#                             未设置时默认取 $ASCEND_TOOLKIT_HOME/toolchain）

cmake_minimum_required(VERSION 3.16)

project(add_custom LANGUAGES CXX)

if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME})
    message(FATAL_ERROR
        "ASCEND_TOOLKIT_HOME is not set. Please source the CANN toolkit "
        "environment script first, e.g.: source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
if(NOT DEFINED ENV{ASCEND_TOOLKIT_TOOLCHAIN})
    set(ASCEND_TOOLKIT_TOOLCHAIN ${ASCEND_TOOLKIT_HOME}/toolchain)
else()
    set(ASCEND_TOOLKIT_TOOLCHAIN $ENV{ASCEND_TOOLKIT_TOOLCHAIN})
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Host 侧：编译 op_host/add_custom.cpp，产出 libadd_custom_host.so
# （tiling 函数与 shape 推导随该动态库一并被 ATC 加载）
add_library(add_custom_host SHARED op_host/add_custom.cpp)

target_include_directories(add_custom_host PRIVATE
    ${ASCEND_TOOLKIT_HOME}/include
    ${ASCEND_TOOLKIT_HOME}/include/experiment
    ${ASCEND_TOOLKIT_HOME}/acllib/include
    ${ASCEND_TOOLKIT_HOME}/ascendc/include
)

target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_TOOLKIT_HOME}/lib64/libascendcl.so
)

set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME add_custom_host
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

install(TARGETS add_custom_host
    LIBRARY DESTINATION lib
)

# Kernel 侧：由 CCE 编译 op_kernel/add_custom.cpp，产物为 .o
# （ATC 打包 .om 模型时会自动加载该目标文件）
find_program(CCE_COMPILER
    NAMES ccec
    HINTS ${ASCEND_TOOLKIT_HOME}/aarch64-linux-gnu/bin ${ASCEND_TOOLKIT_HOME}/bin
)

if(NOT CCE_COMPILER)
    message(WARNING
        "ccec not found under ${ASCEND_TOOLKIT_HOME}. Kernel compilation will be "
        "skipped; please verify the CANN toolkit installation.")
else()
    add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/kernel/add_custom.o
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/kernel
        COMMAND ${CCE_COMPILER}
            --npu-support-arch=ascend310B
            -O3 -std=c++17 -c
            ${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cpp
            -o ${CMAKE_BINARY_DIR}/kernel/add_custom.o
            -I ${ASCEND_TOOLKIT_HOME}/ascendc/include
            -I ${CMAKE_SOURCE_DIR}/op_kernel
        DEPENDS ${CMAKE_SOURCE_DIR}/op_kernel/add_custom.cpp
        COMMENT "Compiling add_custom kernel with ccec"
    )
    add_custom_target(add_custom_kernel ALL
        DEPENDS ${CMAKE_BINARY_DIR}/kernel/add_custom.o
    )
endif()