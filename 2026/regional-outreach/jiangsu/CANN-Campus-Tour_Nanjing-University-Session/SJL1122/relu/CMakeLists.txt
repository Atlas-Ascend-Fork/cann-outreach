# CMakeLists.txt — Relu 自定义算子工程构建配置（AscendC）
#
# 构建方式（由 scripts/build.sh 调用）：
#   cmake -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=ascend910b1 <工程根目录>
#   make -j && make package
#
# 依赖：CANN Toolkit（通过环境变量 ASCEND_HOME_PATH 或默认安装路径定位）

cmake_minimum_required(VERSION 3.16.0)
project(Relu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# 1. 定位 CANN Toolkit
# ---------------------------------------------------------------------------
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    if(EXISTS /usr/local/Ascend/ascend-toolkit/latest)
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
    elseif(EXISTS $ENV{HOME}/Ascend/ascend-toolkit/latest)
        set(ASCEND_CANN_PACKAGE_PATH $ENV{HOME}/Ascend/ascend-toolkit/latest)
    else()
        message(FATAL_ERROR "未检测到 CANN Toolkit，请先安装并设置 ASCEND_HOME_PATH")
    endif()
else()
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
endif()

message(STATUS "CANN Toolkit 路径：${ASCEND_CANN_PACKAGE_PATH}")

# 目标芯片型号（由 build.sh 传入，默认 ascend910b1）
if(NOT SOC_VERSION)
    set(SOC_VERSION ascend910b1)
endif()
message(STATUS "目标芯片型号：${SOC_VERSION}")

# ---------------------------------------------------------------------------
# 2. 引入 CANN 提供的 CMake 工具（add_modules / ascendc_library 等）
# ---------------------------------------------------------------------------
include(${ASCEND_CANN_PACKAGE_PATH}/cmake/utils.cmake)

# ---------------------------------------------------------------------------
# 3. 头文件搜索路径
# ---------------------------------------------------------------------------
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment
    ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof
)

# ---------------------------------------------------------------------------
# 4. 编译算子
#    - op_host：Host 侧（Shape 推导、Tiling、注册），编译为 CPU 共享库
#    - op_kernel：Kernel 侧，由 CANN 工具按目标芯片交叉编译
# ---------------------------------------------------------------------------
file(GLOB_RECURSE RELU_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(relu_host SHARED ${RELU_HOST_SRC})

target_link_libraries(relu_host PRIVATE
    ascend_hal
    register
    graph
    platform
)

# Kernel 侧：ascendc_library 为 CANN utils.cmake 提供的接口，
# 会根据 SOC_VERSION 选择对应芯片的 aic 编译器编译 AscendC 代码
if(COMMAND ascendc_library)
    ascendc_library(relu_kernel SHARED ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/relu_kernel.cpp)
    target_link_libraries(relu_host PRIVATE relu_kernel)
else()
    message(FATAL_ERROR
        "未找到 ascendc_library 接口，请确认 CANN Toolkit 版本 "
        "（${ASCEND_CANN_PACKAGE_PATH}/cmake/utils.cmake 是否存在）")
endif()

# ---------------------------------------------------------------------------
# 5. 安装与打包
#    make package 时生成自定义算子包；make install 时部署头文件与库
# ---------------------------------------------------------------------------
install(TARGETS relu_host
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu_tiling.h
        DESTINATION include)

set(CPACK_PACKAGE_NAME "relu-custom-op")
set(CPACK_PACKAGE_VERSION "1.0.0")
set(CPACK_PACKAGE_DESCRIPTION "Relu operator (AscendC, fp16, ND, 4D)")
include(CPack)
