cmake_minimum_required(VERSION 3.13)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 参数来源：build.sh 传入，或使用默认值
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1")
endif()
if(NOT DEFINED OP_KERNEL_DIR)
    set(OP_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
endif()
if(NOT DEFINED OP_HOST_DIR)
    set(OP_HOST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
endif()

set(ARCH "x86_64")
execute_process(COMMAND uname -m OUTPUT_VARIABLE ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)

set(RUNTIME_LIB_PATH "${ASCEND_CANN_PACKAGE_PATH}/${ARCH}-linux/lib64")
if(NOT EXISTS ${RUNTIME_LIB_PATH})
    set(RUNTIME_LIB_PATH "${ASCEND_CANN_PACKAGE_PATH}/lib64")
endif()

# ---------------- kernel 编译 ----------------
# 使用 ascendc_kernel_build 将 op_kernel/*.cpp 编译为指定SOC的kernel目标文件
set(KERNEL_O ${CMAKE_CURRENT_BINARY_DIR}/add_custom_${SOC_VERSION}.o)
add_custom_command(OUTPUT ${KERNEL_O}
    COMMAND bash -c "source ${ASCEND_CANN_PACKAGE_PATH}/bin/setenv.bash && \
            ascendc_kernel_build -I ${ASCEND_CANN_PACKAGE_PATH} \
            --op_name add_custom \
            --src_files ${OP_KERNEL_DIR}/add_custom.cpp \
            --soc_version ${SOC_VERSION} \
            --input_formats ND,ND,ND \
            --input_types float16,float16,float16 \
            -o ${KERNEL_O}"
    DEPENDS ${OP_KERNEL_DIR}/add_custom.cpp ${OP_HOST_DIR}/add_custom_tiling.h
    COMMENT "Compiling kernel add_custom for ${SOC_VERSION}"
    VERBATIM)

add_custom_target(add_custom_kernel ALL DEPENDS ${KERNEL_O})

# ---------------- host 侧编译 ----------------
# 编译op_host：shape推导 + tiling 实现，生成 libadd_custom_host.so
file(GLOB OP_HOST_SRC ${OP_HOST_DIR}/*.cpp)
add_library(add_custom_host SHARED ${OP_HOST_SRC})
target_include_directories(add_custom_host PRIVATE
    ${OP_HOST_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(add_custom_host PRIVATE
    ${RUNTIME_LIB_PATH}
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
)
target_link_libraries(add_custom_host PRIVATE
    ascendcl
    tiling
    register
    graph
    platform
    c_sec
    pthread
)
add_dependencies(add_custom_host add_custom_kernel)

# 输出目录
set_target_properties(add_custom_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
