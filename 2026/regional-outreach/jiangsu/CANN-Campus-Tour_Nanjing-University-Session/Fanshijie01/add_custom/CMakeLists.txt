cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)

# Ascend CANN 路径（可通过环境变量覆盖）
if (NOT DEFINED ENV{ASCEND_CANN_PACKAGE_RUN_PATH})
    set(ASCEND_CANN_PACKAGE_RUN_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_CANN_PACKAGE_RUN_PATH $ENV{ASCEND_CANN_PACKAGE_RUN_PATH})
endif()

# Host 侧算子实现编译
add_library(add_custom SHARED
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.cpp
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_RUN_PATH}/include
    ${ASCEND_CANN_PACKAGE_RUN_PATH}/include/aicpu
)

target_link_directories(add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_RUN_PATH}/lib64
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    tiling_api
    c_sec
)

# Kernel 侧算子编译（AI Core, float16）
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_SOURCE_DIR}/build_out/add_custom.o
    COMMAND ${ASCEND_CANN_PACKAGE_RUN_PATH}/compiler/ccec/bin/ccec
            --core-type=AI-CORE
            -march=ascend910b3
            -O2
            -I${ASCEND_CANN_PACKAGE_RUN_PATH}/include
            -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
            -c ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
            -o ${CMAKE_CURRENT_SOURCE_DIR}/build_out/add_custom.o
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
    COMMENT "Compiling add_custom kernel with ccec"
)

add_custom_target(add_custom_kernel ALL
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/build_out/add_custom.o
)
