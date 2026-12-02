cmake_minimum_required(VERSION 3.16)
project(ReluCustom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
endif()

message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

include_directories(
    ${ASCEND_HOME_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ----------------------------------------------------------------------------
# Kernel 侧：使用 CANN 提供的 bisheng 编译器生成 AI Core 可执行文件
# ----------------------------------------------------------------------------
find_program(BISHENG_COMPILER
    NAMES bisheng
    PATHS ${ASCEND_HOME_PATH}/compiler/ccec/bin
    NO_DEFAULT_PATH)

if(BISHENG_COMPILER)
    add_custom_target(relu_kernel ALL
        COMMAND ${BISHENG_COMPILER} -I${ASCEND_HOME_PATH}/include
                -I${CMAKE_CURRENT_SOURCE_DIR}
                --aicore -march=ascend910b
                -O2
                -o ${CMAKE_BINARY_DIR}/relu_kernel.o
                ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/relu.cpp
        COMMENT "Compiling relu kernel with bisheng..."
    )
else()
    message(WARNING "bisheng compiler not found, kernel will not be compiled.")
endif()

# ----------------------------------------------------------------------------
# Host 侧：编译 Host 侧注册与 tiling 实现
# ----------------------------------------------------------------------------
if(BISHENG_COMPILER)
    add_custom_target(relu_host ALL
        COMMAND ${BISHENG_COMPILER} -I${ASCEND_HOME_PATH}/include
                -I${CMAKE_CURRENT_SOURCE_DIR}
                -O2 -fPIC -shared
                -o ${CMAKE_BINARY_DIR}/librelu_host.so
                ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu.cpp
        COMMENT "Compiling relu host with bisheng..."
    )
else()
    add_library(relu_host SHARED op_host/relu.cpp)
    target_include_directories(relu_host PRIVATE ${ASCEND_HOME_PATH}/include)
endif()
