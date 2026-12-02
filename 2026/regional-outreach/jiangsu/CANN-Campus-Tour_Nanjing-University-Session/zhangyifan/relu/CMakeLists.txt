# Relu 算子构建脚本（CANN 自定义算子工程）
cmake_minimum_required(VERSION 3.16)

project(Relu)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (NOT DEFINED CMAKE_ASCEND_HOME)
    if (DEFINED ENV{ASCEND_HOME_PATH})
        set(CMAKE_ASCEND_HOME $ENV{ASCEND_HOME_PATH})
    else ()
        set(CMAKE_ASCEND_HOME /usr/local/Ascend/ascend-toolkit/latest)
    endif ()
endif ()
set(ASCEND_HOME ${CMAKE_ASCEND_HOME})
include_directories(${ASCEND_HOME}/include)
link_directories(${ASCEND_HOST_LIB_DIR} ${ASCEND_HOME}/lib64)
add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

# ---------------- op_host ----------------
file(GLOB_RECURSE OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(relu_host SHARED ${OP_HOST_SRC})
target_include_directories(relu_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_HOME}/include
    ${ASCEND_HOME}/include/graph
    ${ASCEND_HOME}/include/register
)
target_link_libraries(relu_host PRIVATE
    ascend_graph
    register
    tiling_api
    c_sec
)

# ---------------- op_kernel（设备侧，使用 ai/cpu 目录约定）----------------
file(GLOB_RECURSE OP_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
add_custom_target(relu_kernel ALL
    COMMAND ${CMAKE_COMMAND} -E echo "op_kernel 由 CANN 工具链（ascendc_kernel_build / msopgen 打包流程）编译"
    SOURCES ${OP_KERNEL_SRC}
)

# ---------------- 安装 ----------------
install(TARGETS relu_host
    LIBRARY DESTINATION lib
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu_tiling.h
    DESTINATION include
)
