# ============================================================================
# Relu 算子（Ascend C，Kernel 直调方式）构建配置
# ============================================================================
#
# 功能：构建 Relu 算子（y = max(x, 0)）的 Kernel 库与 Host 直调可执行程序。
# 规格：输入 / 输出各 1 个，float16，ND，4 维 shape [N4, N3, N2, N1]。
#
# 支持三种运行模式（-DRUN_MODE=...）：
#   npu : 真机运行（默认），Kernel 编译为 Ascend C Kernel 库，Host 通过 ACL + Kernel Launch 下发
#   sim : 仿真运行，与 npu 使用相同的 Kernel 库，运行时加载仿真器动态库
#   cpu : CPU 调试（tikicpulib），在 Host 上模拟执行 Kernel，用于快速验证算子逻辑
#
# 常用构建命令（由 build.sh 封装）：
#   bash build.sh --run-mode npu --soc-version Ascend910B1
# ============================================================================

cmake_minimum_required(VERSION 3.16)
project(relu_custom C CXX)

set(RUN_MODE "npu" CACHE STRING "运行模式: cpu / sim / npu")
set(SOC_VERSION "Ascend910B1" CACHE STRING
    "SoC 型号，建议 Ascend910Bx / Ascend310Bx 系列（尾块使用 DataCopyPad；310P 需改造尾块分支）")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN 安装根目录")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "构建类型: Release / Debug" FORCE)
endif()

# ---------------------------------------------------------------------------
# CANN 安装路径检查
# ---------------------------------------------------------------------------
if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
            CACHE PATH "CANN 安装根目录" FORCE)
    else()
        message(FATAL_ERROR
            "未找到 CANN 安装目录。请先执行 source <CANN>/set_env.sh，"
            "或通过 -DASCEND_CANN_PACKAGE_PATH=<CANN 路径> 指定。")
    endif()
endif()
if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR "ASCEND_CANN_PACKAGE_PATH 不存在: ${ASCEND_CANN_PACKAGE_PATH}")
endif()

# ---------------------------------------------------------------------------
# 源文件
# ---------------------------------------------------------------------------
set(KERNEL_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/relu_kernel.cpp
)
set(HOST_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu_host.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/relu_tiling.cpp
)

# ---------------------------------------------------------------------------
# Kernel 库：按运行模式选择编译方式
# ---------------------------------------------------------------------------
if("${RUN_MODE}" STREQUAL "cpu")
    # CPU 调试模式：使用 tikicpulib 在 Host 上模拟 Kernel 执行。
    # 采用追加方式而不是覆盖 CMAKE_PREFIX_PATH：避免用户环境已设置该变量时找不到 tikicpulib。
    list(APPEND CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/tikicpulib/lib/cmake")
    find_package(tikicpulib REQUIRED)

    add_library(ascendc_kernels_${RUN_MODE} SHARED ${KERNEL_FILES})
    # PUBLIC 链接会把 tikicpulib 的编译定义（ASCENDC_CPU_DEBUG 等）传递给 Host 目标
    target_link_libraries(ascendc_kernels_${RUN_MODE} PUBLIC tikicpulib::${SOC_VERSION})
    target_compile_options(ascendc_kernels_${RUN_MODE} PRIVATE -g -O0 -std=c++17)
elseif("${RUN_MODE}" STREQUAL "sim" OR "${RUN_MODE}" STREQUAL "npu")
    # 真机 / 仿真模式：使用 ascendc_kernel_cmake 提供的 ascendc_library 编译 Kernel
    if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    else()
        message(FATAL_ERROR
            "未找到 ascendc_kernel_cmake 目录，请检查 CANN 安装是否完整: "
            "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    endif()
    include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")

    ascendc_library(ascendc_kernels_${RUN_MODE} SHARED ${KERNEL_FILES})
else()
    message(FATAL_ERROR "非法的 RUN_MODE: ${RUN_MODE}，可选值为 cpu / sim / npu")
endif()

# ---------------------------------------------------------------------------
# Host 可执行程序
# ---------------------------------------------------------------------------
add_executable(relu_custom ${HOST_FILES})

target_include_directories(relu_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# -D_GLIBCXX_USE_CXX11_ABI=0：与 CANN 运行时库保持 ABI 一致
#   Release 下启用 -O2；Debug 下保留 -g 并关闭优化，便于定位问题
target_compile_options(relu_custom PRIVATE
    -D_GLIBCXX_USE_CXX11_ABI=0 -Wall -Werror
    $<$<CONFIG:Debug>:-g;-O0>
    $<$<NOT:$<CONFIG:Debug>>:-O2>
)

target_link_libraries(relu_custom PRIVATE ascendc_kernels_${RUN_MODE})
if("${RUN_MODE}" STREQUAL "cpu")
    target_link_libraries(relu_custom PRIVATE ascendcl)
else()
    target_link_libraries(relu_custom PRIVATE host_intf_pub)
endif()

# 可执行文件统一输出到 build/ 目录（不污染工程根目录，也不提供 install 规则）
set_target_properties(relu_custom PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

message(STATUS "Relu 算子构建配置: RUN_MODE=${RUN_MODE}, SOC_VERSION=${SOC_VERSION}, "
               "ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")
