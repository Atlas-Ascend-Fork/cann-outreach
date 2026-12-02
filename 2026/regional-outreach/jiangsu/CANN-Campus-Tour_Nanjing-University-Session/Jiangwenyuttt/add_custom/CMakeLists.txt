cmake_minimum_required(VERSION 3.10)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# 在 CANN 环境（Linux + Ascend NPU）下构建自定义算子：
#   build/libtiling.so  <- op_host/add_custom_tiling.cpp
#   build/libkernel.so  <- op_kernel/add_custom.cpp （-x AscendC）
# 产物命名遵循 CANN 自定义算子约定。
# ---------------------------------------------------------------------------
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
elseif(NOT DEFINED ASCEND_HOME_PATH)
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

if(NOT EXISTS "${ASCEND_HOME_PATH}/include")
    message(WARNING "ASCEND_HOME_PATH (${ASCEND_HOME_PATH}) 未找到，跳过算子构建。请在 CANN 环境中执行 bash scripts/build.sh。")
    return()
endif()

message(STATUS "Ascend toolkit path: ${ASCEND_HOME_PATH}")
include_directories(${ASCEND_HOME_PATH}/include)
link_directories(${ASCEND_HOME_PATH}/lib64)

# --- op_host: tiling 库 ---
add_library(add_custom_tiling SHARED
    op_host/add_custom_tiling.cpp
)
set_target_properties(add_custom_tiling PROPERTIES OUTPUT_NAME tiling)
target_include_directories(add_custom_tiling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_link_libraries(add_custom_tiling PRIVATE tiling)

# --- op_kernel: AscendC 内核 ---
add_library(add_custom_kernel SHARED
    op_kernel/add_custom.cpp
)
set_target_properties(add_custom_kernel PROPERTIES OUTPUT_NAME kernel)
target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)
target_compile_options(add_custom_kernel PRIVATE -x AscendC --std=c++14 -fvisibility=hidden)
