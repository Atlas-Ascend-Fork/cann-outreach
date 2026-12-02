cmake_minimum_required(VERSION 3.16)
project(add_custom)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
        CACHE PATH "CANN 软件包安装路径")
endif()

set(CMAKE_CXX_COMPILER ${ASCEND_CANN_PACKAGE_PATH}/runtime/x86_64-linux/ascendc/standalone/compiler/ccec/ccec_compiler)
set(CMAKE_CXX_COMPILER_LAUNCHER "" CACHE STRING "" FORCE)

# ---- Host 侧（tiling 实现）----
file(GLOB_RECURSE OP_HOST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_optiling SHARED ${OP_HOST_SOURCES})
target_include_directories(cust_optiling PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)
target_compile_definitions(cust_optiling PRIVATE OP_TILING)
target_link_libraries(cust_optiling PRIVATE
    -L${ASCEND_CANN_PACKAGE_PATH}/lib64
    -ltiling_api
    -lregister
    -lplatform
    -lc_base
)

# ---- Kernel 侧（Ascend C 编译由 build.sh 调用 ccec / 复用算子工程模板完成）----
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernel)
add_custom_target(kernel ALL
    COMMAND ${CMAKE_COMMAND} -E echo "kernel sources compiled by build.sh (ascendc)"
    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
)

install(TARGETS cust_optiling LIBRARY DESTINATION lib)
