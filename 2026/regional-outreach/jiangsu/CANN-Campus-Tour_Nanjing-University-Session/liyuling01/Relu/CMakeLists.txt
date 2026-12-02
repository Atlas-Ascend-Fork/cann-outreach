# ============================================================================
# CMake 构建配置 - Relu 自定义算子（Ascend C / CANN 工程化构建）
# ============================================================================
#
# 算子：Relu（y = max(x, 0)）
# 输入：x，float16，4 维 Shape [N4, N3, N2, N1]，ND 格式
# 输出：y，float16，同 x，ND 格式
#
# 构建产物（默认安装到 build_out/packages/vendors/customize/）：
#   - op_proto 库 : libcust_opsproto_rt2.0.so（算子原型注册）
#   - tiling 库   : libcust_opmaster_rt2.0.so（Host 侧 Tiling 计算）
#   - kernel 二进制: relu.o（AI Core 核函数）
#
# 常用变量（-D 传入，均有默认/环境变量回退）：
#   ASCEND_CANN_PACKAGE_PATH : CANN 软件包安装路径（默认取 $ASCEND_HOME_PATH）
#   vendor_name            : 自定义算子厂商名（默认 customize）
#   ASCEND_COMPUTE_UNIT    : 目标计算单元（默认 ascend910b）
# ============================================================================

cmake_minimum_required(VERSION 3.16.0)

# ----------------------------------------------------------------------------
# 1. CANN 软件包路径解析
# ----------------------------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    elseif(DEFINED ENV{BASE_LIBS_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{BASE_LIBS_PATH})
    elseif(DEFINED ENV{ASCEND_AICPU_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_AICPU_PATH})
    else()
        message(FATAL_ERROR "未找到 CANN 软件包路径，请通过 -DASCEND_CANN_PACKAGE_PATH 或环境变量 ASCEND_HOME_PATH / BASE_LIBS_PATH / ASCEND_AICPU_PATH 指定")
    endif()
endif()
get_filename_component(ASCEND_CANN_PACKAGE_PATH "${ASCEND_CANN_PACKAGE_PATH}" ABSOLUTE)
if(NOT EXISTS ${ASCEND_CANN_PACKAGE_PATH})
    message(FATAL_ERROR "CANN 软件包路径不存在: ${ASCEND_CANN_PACKAGE_PATH}")
endif()
message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")

# ----------------------------------------------------------------------------
# 2. 厂商名与目标计算单元
# ----------------------------------------------------------------------------
if(NOT DEFINED vendor_name)
    set(vendor_name customize)
endif()
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT ascend910b)
endif()

# ----------------------------------------------------------------------------
# 3. 平台检测与 Host 编译器选择
# ----------------------------------------------------------------------------
execute_process(COMMAND uname -m
    OUTPUT_VARIABLE CANN_SYSTEM_PROCESSOR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT (CANN_SYSTEM_PROCESSOR STREQUAL "x86_64" OR CANN_SYSTEM_PROCESSOR STREQUAL "aarch64"))
    message(FATAL_ERROR "不支持的系统架构: ${CANN_SYSTEM_PROCESSOR}（仅支持 x86_64 / aarch64）")
endif()

# 优先使用 CANN 软件包自带 g++，找不到则回退到系统 g++
find_program(TOOLKIT_GXX NAMES g++
    PATHS ${ASCEND_CANN_PACKAGE_PATH}/${CANN_SYSTEM_PROCESSOR}-linux/bin
    NO_DEFAULT_PATH
)
if(TOOLKIT_GXX)
    set(CMAKE_CXX_COMPILER ${TOOLKIT_GXX})
endif()

project(Relu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# DDK 头文件与库文件路径
set(ASCEND_DDK_INCLUDE_DIR ${ASCEND_CANN_PACKAGE_PATH}/include)
set(ASCEND_DDK_LIB_DIR ${ASCEND_CANN_PACKAGE_PATH}/${CANN_SYSTEM_PROCESSOR}-linux/lib64/cann/${CANN_SYSTEM_PROCESSOR})
include_directories(${ASCEND_DDK_INCLUDE_DIR})
link_directories(${ASCEND_DDK_LIB_DIR})

# ----------------------------------------------------------------------------
# 4. Kernel 编译器（bisheng，多候选路径自动探测）
# ----------------------------------------------------------------------------
find_program(BISHENG_COMPILER NAMES bisheng
    PATHS
        ${ASCEND_CANN_PACKAGE_PATH}/tools/ascendc/bisheng/bin
        ${ASCEND_CANN_PACKAGE_PATH}/tools/ascendc/ccec/bin
        ${ASCEND_CANN_PACKAGE_PATH}/tools/bisheng/bin
    NO_DEFAULT_PATH
)
if(NOT BISHENG_COMPILER)
    message(FATAL_ERROR "未找到 bisheng 编译器，请检查 CANN 软件包 ${ASCEND_CANN_PACKAGE_PATH} 是否完整安装")
endif()
message(STATUS "bisheng compiler: ${BISHENG_COMPILER}")

# ----------------------------------------------------------------------------
# 5. 子目录构建
# ----------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# ----------------------------------------------------------------------------
# 6. 安装与打包
# ----------------------------------------------------------------------------
set(CMAKE_INSTALL_PREFIX ${CMAKE_BINARY_DIR} CACHE PATH "install prefix" FORCE)

# 生成版本信息文件
file(WRITE ${CMAKE_BINARY_DIR}/version.info
     "vendor=${vendor_name}\ncompute_unit=${ASCEND_COMPUTE_UNIT}\n")
install(FILES ${CMAKE_BINARY_DIR}/version.info
        DESTINATION packages/vendors/${vendor_name}/)

# 打包为 opp 压缩包（make package -> build_out/Relu_opp_<arch>.tar.gz）
set(CPACK_PACKAGE_NAME Relu_opp)
set(CPACK_PACKAGE_VERSION 1.0.0)
set(CPACK_PACKAGE_DESCRIPTION "Relu custom operator (Ascend C) opp package")
set(CPACK_GENERATOR TXZ)
set(CPACK_PACKAGE_FILE_NAME Relu_opp_${CANN_SYSTEM_PROCESSOR})
set(CPACK_INSTALL_PREFIX /)
include(CPack)
