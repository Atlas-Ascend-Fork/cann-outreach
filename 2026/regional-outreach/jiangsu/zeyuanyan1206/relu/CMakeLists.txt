cmake_minimum_required(VERSION 3.16)
project(Relu)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# CANN Toolkit 安装路径，可在 cmake 时通过 -DASCEND_CANN_PACKAGE_PATH=... 覆盖
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

if (NOT EXISTS ${ASCEND_CANN_PACKAGE_PATH})
    message(FATAL_ERROR "ASCEND_CANN_PACKAGE_PATH 不存在: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

add_definitions(-D_GLIBCXX_USE_CXX11_ABI=0)

# ---------------- host 侧 ----------------
# 编译前请先 source ${ASCEND_CANN_PACKAGE_PATH}/set_env.sh
set(OPHOST_TARGET ophost_relu)
file(GLOB OPHOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(${OPHOST_TARGET} SHARED ${OPHOST_SRC})
target_include_directories(${OPHOST_TARGET}
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/exe_graph
        ${ASCEND_CANN_PACKAGE_PATH}/include/graph)
target_link_directories(${OPHOST_TARGET} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
# 库名在不同 CANN 版本可能有差异，若链接失败请检查 lib64 下的实际库名
target_link_libraries(${OPHOST_TARGET}
        graph
        ge_runner
        register
        platform)

# ---------------- device 侧 ----------------
# op_kernel/relu.cpp 不由本文件编译：AscendC kernel 需经 ccec 工具链
# （随算子包打包或 aclnn 单算子工程流程）编译，见 README。

# ---------------- 安装 ----------------
install(TARGETS ${OPHOST_TARGET}
        LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/op_impl/ai_core/tbe)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu_tiling.h
        DESTINATION ${CMAKE_INSTALL_PREFIX}/op_impl/ai_core/tbe/include)
