cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 包路径：优先使用环境变量 ASCEND_HOME_PATH
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()
message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)
add_compile_options(-fPIC -std=c++17)

# ---------------- Host 侧：算子注册与 tiling ----------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_op_proto SHARED ${HOST_SRC})
target_include_directories(cust_op_proto PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/ge
    ${ASCEND_CANN_PACKAGE_PATH}/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/runtime/include
    ${ASCEND_CANN_PACKAGE_PATH}/tiling
)
target_link_directories(cust_op_proto PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/stub
)
target_link_libraries(cust_op_proto PRIVATE
    ascendcl
    register
    graph
    tiling
    platform
    c_sec
)

# ---------------- Kernel 侧：Ascend C 内核编译 ----------------
# 由 scripts/build_kernel.sh 调用 CANN 自带 ccec 编译器交叉编译
file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
add_custom_target(cust_kernel ALL
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernel.sh
            ${ASCEND_CANN_PACKAGE_PATH}
            ${CMAKE_CURRENT_BINARY_DIR}
            ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "Compiling Ascend C kernel add_custom"
    VERBATIM
)

add_dependencies(cust_op_proto cust_kernel)
