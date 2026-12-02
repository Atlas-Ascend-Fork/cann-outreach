# gcd123 算子构建配置
cmake_minimum_required(VERSION 3.16)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

set(CANN_INC_DIR ${ASCEND_HOME_PATH}/include)
set(CANN_LIB_DIR ${ASCEND_HOME_PATH}/lib64)
set(ASCEND_RUNTIME_DIR ${ASCEND_HOME_PATH}/runtime/lib64)

# ---------------- Host 侧 ----------------
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(gcd123_host SHARED ${OP_HOST_SRC})

target_include_directories(gcd123_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INC_DIR}
    ${CANN_INC_DIR}/graph
)

target_link_directories(gcd123_host PRIVATE ${CANN_LIB_DIR} ${ASCEND_RUNTIME_DIR})
target_link_libraries(gcd123_host PRIVATE
    ascendcl
    register
    tiling_api
    graph
    ge_common
    c_sec
)

# ---------------- Kernel 侧 ----------------
# 通过 CANN 的 AscendC 编译器 bisheng 将 Kernel 编译为设备目标文件
find_program(BISHENG_COMPILER bisheng
    HINTS ${ASCEND_HOME_PATH}/bin /usr/local/Ascend/ascend-toolkit/latest/bin)

if(BISHENG_COMPILER)
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gcd123.o
        COMMAND ${BISHENG_COMPILER} --backend=core
                -I ${CMAKE_CURRENT_SOURCE_DIR}/op_host
                -I ${CANN_INC_DIR}
                -o ${CMAKE_CURRENT_BINARY_DIR}/gcd123.o
                ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/gcd123.cpp
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/gcd123.cpp
                ${CMAKE_CURRENT_SOURCE_DIR}/op_host/gcd123_tiling.h
        COMMENT "Compiling gcd123 kernel with bisheng"
    )
    add_custom_target(gcd123_kernel ALL
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gcd123.o
    )
else()
    message(WARNING "未找到 bisheng 编译器，跳过 Kernel 侧编译（Host 侧仍可构建）。")
endif()
