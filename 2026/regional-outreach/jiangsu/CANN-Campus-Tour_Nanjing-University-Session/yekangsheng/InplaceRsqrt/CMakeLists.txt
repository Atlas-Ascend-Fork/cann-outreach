cmake_minimum_required(VERSION 3.16)
project(inplace_rsqrt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS "-fPIC ${CMAKE_CXX_FLAGS}")

# ---------------- CANN 开发包路径 ----------------
if (NOT DEFINED ASCEND_HOME_PATH)
    if (DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")
if (NOT EXISTS ${ASCEND_HOME_PATH})
    message(FATAL_ERROR "CANN toolkit not found at ${ASCEND_HOME_PATH}, please source set_env.sh first")
endif()

# ---------------- 1. Host 侧算子注册库 ----------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(inplace_rsqrt SHARED ${HOST_SRC})

target_include_directories(inplace_rsqrt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/runtime
)

find_library(GE_RUNNER_LIB ge_runner ${ASCEND_HOME_PATH}/lib64 ${ASCEND_HOME_PATH}/runtime/lib64)
find_library(ASCENDCL_LIB ascendcl ${ASCEND_HOME_PATH}/lib64 ${ASCEND_HOME_PATH}/runtime/lib64)
find_library(REGISTER_LIB register ${ASCEND_HOME_PATH}/lib64 ${ASCEND_HOME_PATH}/runtime/lib64)
find_library(TILING_LIB tiling_api ${ASCEND_HOME_PATH}/lib64 ${ASCEND_HOME_PATH}/runtime/lib64)

target_link_libraries(inplace_rsqrt PRIVATE
    ${GE_RUNNER_LIB}
    ${ASCENDCL_LIB}
    ${REGISTER_LIB}
    ${TILING_LIB}
    c_sec
)

# ---------------- 2. Kernel 侧（AscendC kernel）----------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/inplace_rsqrt.cpp)
set(KERNEL_OUT_DIR ${CMAKE_BINARY_DIR}/op_kernel)
file(MAKE_DIRECTORY ${KERNEL_OUT_DIR})

if (NOT SOC_VERSION)
    set(SOC_VERSION ascend910b)
endif()
message(STATUS "SOC_VERSION: ${SOC_VERSION}")

# 使用 CANN 提供的 bisheng/ccec 工具链编译 kernel
set(KERNEL_OBJ ${KERNEL_OUT_DIR}/inplace_rsqrt.o)
add_custom_command(OUTPUT ${KERNEL_OBJ}
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernel.sh
            ${SOC_VERSION} ${ASCEND_HOME_PATH} ${KERNEL_SRC} ${KERNEL_OBJ}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling AscendC kernel inplace_rsqrt.cpp ..."
)
add_custom_target(kernel_target ALL DEPENDS ${KERNEL_OBJ})

# ---------------- 3. 输出归集 ----------------
add_custom_target(copy_out ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory ${KERNEL_OUT_DIR} ${CMAKE_BINARY_DIR}/
    DEPENDS kernel_target
)
