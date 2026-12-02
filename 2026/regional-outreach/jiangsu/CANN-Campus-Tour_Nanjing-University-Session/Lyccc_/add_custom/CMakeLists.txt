# @file CMakeLists.txt
# @brief add_custom 算子工程构建配置
#
# 构建 Host 侧算子库 libadd_custom_host.so 与 Kernel 侧算子库 libadd_custom_kernel.so。
# 可通过 -DASCEND_CANN_PACKAGE_PATH=<path> 指定 CANN 包路径。

cmake_minimum_required(VERSION 3.5.1)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE "Release")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# 头文件搜索路径: Host 与 Kernel 共用 add_custom_tiling.h
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# ------------------------------------------------------------------
# Host 侧算子库: InferShape / Tiling / 算子注册
# ------------------------------------------------------------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(add_custom_host SHARED ${HOST_SRC})
target_link_libraries(add_custom_host PRIVATE
    -L${ASCEND_CANN_PACKAGE_PATH}/lib64
    -lascendcl
    -ltiling_api
    -lregister
    -lgraph
    -lc_sec
)

# ------------------------------------------------------------------
# Kernel 侧算子库: 使用昇腾 C++ 编译器 (ccec) 编译 Kernel 实现
# ------------------------------------------------------------------
find_program(CCEC_COMPILER ccec HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec/bin)
if(CCEC_COMPILER)
    message(STATUS "ccec found: ${CCEC_COMPILER}")
    set(KERNEL_OBJ add_custom.o)
    set(KERNEL_LIB ${CMAKE_CURRENT_BINARY_DIR}/libadd_custom_kernel.so)

    add_custom_command(OUTPUT ${KERNEL_OBJ}
        COMMAND ${CCEC_COMPILER} --backend=dc --cce-aicore=on
                -I${ASCEND_CANN_PACKAGE_PATH}/include
                -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -I${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
                -c ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
                -o ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_OBJ}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
                ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h
        COMMENT "Compiling kernel add_custom.cpp with ccec"
    )
    add_custom_target(add_custom_kernel ALL
        COMMAND ar cr ${KERNEL_LIB} ${CMAKE_CURRENT_BINARY_DIR}/${KERNEL_OBJ}
        DEPENDS ${KERNEL_OBJ}
        COMMENT "Packing kernel library libadd_custom_kernel.so"
    )
else()
    message(WARNING "ccec not found, kernel target will be skipped. "
                    "Please install CANN toolkit or set ASCEND_CANN_PACKAGE_PATH correctly.")
endif()

# ------------------------------------------------------------------
# 安装: 将产物安装到 build/install 目录
# ------------------------------------------------------------------
install(TARGETS add_custom_host
        LIBRARY DESTINATION lib
)
