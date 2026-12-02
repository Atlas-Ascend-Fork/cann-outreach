# ==============================================================================
# add_custom 算子工程构建配置（Ascend C / Kernel 直调方式）
#
# 构建产物：
#   out/bin/add_custom_test              Host 侧可执行程序（含 ACL 调度与 Tiling 计算）
#   out/lib/libascendc_kernels_<mode>.so Ascend C Kernel 动态库（由 bisheng 编译）
#
# 由 build.sh 传入的关键变量：
#   RUN_MODE                 cpu / sim / npu
#   SOC_VERSION              昇腾 AI 处理器型号
#   ASCEND_CANN_PACKAGE_PATH CANN 开发套件安装路径
# ==============================================================================
cmake_minimum_required(VERSION 3.16)
project(AscendCAddCustom LANGUAGES CXX)

# ---------------------------------------------------------------- 构建参数
set(RUN_MODE "npu" CACHE STRING "运行模式: cpu(CPU调测) / sim(NPU仿真) / npu(上板)")
set(SOC_VERSION "Ascend910B1" CACHE STRING "昇腾 AI 处理器型号")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE STRING "CANN 开发套件安装路径")

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type Release/Debug" FORCE)
endif()
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_LIST_DIR}/out" CACHE PATH
        "算子工程产物安装目录" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(GNUInstallDirs)

if(NOT (RUN_MODE STREQUAL "cpu" OR RUN_MODE STREQUAL "sim" OR RUN_MODE STREQUAL "npu"))
    message(FATAL_ERROR "invalid RUN_MODE: ${RUN_MODE}, expect cpu / sim / npu")
endif()

set(HOST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
set(KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
set(KERNEL_FILES "${KERNEL_DIR}/add_custom.cpp")

# CANN 头文件与运行库（acl/acl.h、libascendcl.so 等）
include_directories("${ASCEND_CANN_PACKAGE_PATH}/include")
link_directories("${ASCEND_CANN_PACKAGE_PATH}/lib64")

# ------------------------------------------------ 定位 Ascend C Kernel 工具链
# 不同 CANN 版本中 ascendc_kernel_cmake 可能位于 compiler/ 或 tools/ 下。
if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR
        "ascendc_kernel_cmake does not exist, please check ASCEND_CANN_PACKAGE_PATH "
        "(${ASCEND_CANN_PACKAGE_PATH}) and whether the CANN toolkit is installed")
endif()

# ------------------------------------------------------- 1. 编译 Kernel 侧
if(RUN_MODE STREQUAL "cpu")
    # CPU 调测模式：用 tikicpulib 把 __aicore__ 核函数编译成 Host 可调用代码。
    if(NOT DEFINED ENV{CMAKE_PREFIX_PATH})
        set(CMAKE_PREFIX_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/tikicpulib/lib/cmake")
    endif()
    find_package(tikicpulib REQUIRED)
    add_library(ascendc_kernels_${RUN_MODE} SHARED ${KERNEL_FILES})
    target_link_libraries(ascendc_kernels_${RUN_MODE} PUBLIC tikicpulib::${SOC_VERSION})
    target_compile_options(ascendc_kernels_${RUN_MODE} PRIVATE
        -g -O0 -std=c++17 -DASCENDC_CPU_DEBUG)
else()
    # NPU / 仿真模式：使用 CANN 提供的 ascendc_library，把 op_kernel 交给 bisheng 编译。
    include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    ascendc_library(ascendc_kernels_${RUN_MODE} SHARED ${KERNEL_FILES})
endif()

# 仅对普通（非 IMPORTED）目标追加安装规则，兼容不同 CANN 版本的实现。
if(TARGET ascendc_kernels_${RUN_MODE})
    get_target_property(_kernel_imported ascendc_kernels_${RUN_MODE} IMPORTED)
    if(NOT _kernel_imported)
        install(TARGETS ascendc_kernels_${RUN_MODE}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
endif()

# ---------------------------------------------------------- 2. 编译 Host 侧
add_executable(add_custom_test "${HOST_DIR}/add_custom.cpp")
target_include_directories(add_custom_test PRIVATE "${HOST_DIR}")
target_compile_options(add_custom_test PRIVATE
    -O2 -std=c++17 -Wall -D_GLIBCXX_USE_CXX11_ABI=0)

if(RUN_MODE STREQUAL "cpu")
    target_compile_definitions(add_custom_test PRIVATE ASCENDC_CPU_DEBUG)
    target_link_libraries(add_custom_test PRIVATE ascendc_kernels_${RUN_MODE} ascendcl)
else()
    # host_intf_pub 由 ascendc.cmake 提供，负责把 Host 程序与 Kernel 动态库连接起来。
    target_link_libraries(add_custom_test PRIVATE ascendc_kernels_${RUN_MODE} host_intf_pub)
endif()

install(TARGETS add_custom_test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

message(STATUS "add_custom build config:")
message(STATUS "  RUN_MODE                 = ${RUN_MODE}")
message(STATUS "  SOC_VERSION              = ${SOC_VERSION}")
message(STATUS "  ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "  CMAKE_INSTALL_PREFIX     = ${CMAKE_INSTALL_PREFIX}")
