# add_custom 算子工程 CMake 构建脚本
# 由 build.sh 调用; 也可手动:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   cmake -B build -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   cmake --build build

cmake_minimum_required(VERSION 3.16)
project(AddCustom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

# CANN 包路径
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# ---------- kernel 侧: 交叉编译为 NPU 可执行 ----------
find_package(ascendc REQUIRED PATHS ${ASCEND_CANN_PACKAGE_PATH})
ascendc_library(add_custom_kernel SHARED op_kernel/add_custom.cpp)
target_include_directories(add_custom_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include)

# ---------- host 侧: shape/dtype 推导 + Tiling + 算子注册 ----------
add_library(add_custom_host SHARED op_host/add_custom.cpp)
target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/runtime/include)
target_link_libraries(add_custom_host PRIVATE
    ascendcl
    register
    graph
    meta_register)
