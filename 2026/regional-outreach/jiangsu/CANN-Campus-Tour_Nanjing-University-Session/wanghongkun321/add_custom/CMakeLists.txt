# =============================================================================
# AddCustom 算子工程 CMake 构建配置
#
# 支持两种构建模式:
#   1. NPU 模式（默认, -DASCENDC_CPU_MODE=OFF）
#      使用 ccec 交叉编译器编译 Ascend C Kernel，并组装为符合 CANN 规范的
#      自定义算子包，安装到:
#          ${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom/
#          ├── config.ini                        算子包加载优先级配置
#          ├── version.info                      算子包版本信息
#          ├── framework/libcust_op_master.so    Host 侧 tiling 实现
#          ├── op_proto/libcust_op_proto.so      算子原型注册
#          └── op_impl/ai_core/tbe/kernel/<SOC_VERSION>/add_custom.o  Kernel 二进制
#
#   2. CPU 调试模式（-DASCENDC_CPU_MODE=ON）
#      以 -DASCENDC_CPU_DEBUG 将 op_kernel/add_custom.cpp 编译为可执行程序
#      add_custom_cpu（Ascend C 直调模式），在 Host CPU 上模拟 AI Core 执行，
#      用于无 NPU 环境的本地开发调试。
#
# 相关环境变量 / 缓存变量:
#   ASCEND_TOOLKIT_HOME     CANN 工具包安装路径（NPU 模式必需）
#   ASCEND_CUSTOM_OPP_PATH  自定义算子包安装路径（默认 ${ASCEND_TOOLKIT_HOME}/opp）
#   SOC_VERSION             目标芯片型号（默认 ascend910b，如 ascend910b1）
#   OP_PACKAGE_VERSION      算子包版本号（默认 1.0.0）
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(ASCENDC_CPU_MODE "编译 Ascend C CPU 调试模式（直调模式）可执行程序" OFF)

# ------------------------- 算子基础信息 -------------------------
set(OP_NAME "add_custom")  # 算子名称：与 Kernel 入口函数名、算子包目录名一致
set(OP_PACKAGE_VERSION "1.0.0" CACHE STRING "自定义算子包版本号")
set(OP_HOST_DIR   ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
set(OP_KERNEL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)

# 从环境变量读取 CANN 相关路径（也可通过 -D 命令行选项覆盖）
if(NOT ASCEND_TOOLKIT_HOME AND DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
endif()
if(NOT ASCEND_CUSTOM_OPP_PATH AND DEFINED ENV{ASCEND_CUSTOM_OPP_PATH})
    set(ASCEND_CUSTOM_OPP_PATH $ENV{ASCEND_CUSTOM_OPP_PATH})
endif()
if(NOT SOC_VERSION)
    if(DEFINED ENV{SOC_VERSION})
        set(SOC_VERSION $ENV{SOC_VERSION})
    else()
        set(SOC_VERSION "ascend910b")
    endif()
endif()

if(ASCENDC_CPU_MODE)
    # =========================================================================
    # CPU 调试模式（Ascend C 直调模式）
    # 产物: ${CMAKE_BINARY_DIR}/add_custom_cpu
    # 运行: ./add_custom_cpu x.bin y.bin z_out.bin [z_golden.bin]
    # =========================================================================
    add_executable(${OP_NAME}_cpu ${OP_KERNEL_DIR}/add_custom.cpp)
    target_compile_definitions(${OP_NAME}_cpu PRIVATE ASCENDC_CPU_DEBUG)
    target_include_directories(${OP_NAME}_cpu PRIVATE ${OP_HOST_DIR})
    if(ASCEND_TOOLKIT_HOME)
        target_include_directories(${OP_NAME}_cpu PRIVATE
            ${ASCEND_TOOLKIT_HOME}/tools/tik/include  # Ascend C 内核头文件（kernel_operator.h 等）
            ${ASCEND_TOOLKIT_HOME}/include            # CANN 运行时头文件
        )
    else()
        message(WARNING "未设置 ASCEND_TOOLKIT_HOME：请确保 Ascend C 头文件(kernel_operator.h)可通过系统路径找到")
    endif()
    message(STATUS "[add_custom] CPU 调试模式，输出程序: ${CMAKE_BINARY_DIR}/${OP_NAME}_cpu")
else()
    # =========================================================================
    # NPU 模式：编译自定义算子包
    # =========================================================================
    if(NOT ASCEND_TOOLKIT_HOME)
        message(FATAL_ERROR
            "未设置 ASCEND_TOOLKIT_HOME：请先 source CANN 环境（source <安装路径>/ascend-toolkit/set_env.sh），"
            "或通过 -DASCEND_TOOLKIT_HOME=<路径> 指定")
    endif()
    if(NOT ASCEND_CUSTOM_OPP_PATH)
        set(ASCEND_CUSTOM_OPP_PATH ${ASCEND_TOOLKIT_HOME}/opp)
        message(WARNING "未设置 ASCEND_CUSTOM_OPP_PATH，算子包将安装到默认路径: ${ASCEND_CUSTOM_OPP_PATH}")
    endif()
    set(VENDOR_PACKAGE_DIR ${ASCEND_CUSTOM_OPP_PATH}/vendors/${OP_NAME})

    # ---------------------- 1. 定位 ccec 交叉编译器 ----------------------
    set(CCEC_COMPILER ${ASCEND_TOOLKIT_HOME}/toolkit/toolchain/hcc/bin/ccec)
    if(NOT EXISTS ${CCEC_COMPILER})
        find_program(CCEC_COMPILER_IN_PATH ccec)
        if(CCEC_COMPILER_IN_PATH)
            set(CCEC_COMPILER ${CCEC_COMPILER_IN_PATH})
        else()
            message(FATAL_ERROR "未找到 ccec 编译器，预期位置: ${CCEC_COMPILER}")
        endif()
    endif()
    message(STATUS "[add_custom] ccec 编译器: ${CCEC_COMPILER}")
    message(STATUS "[add_custom] 目标芯片 (SOC_VERSION): ${SOC_VERSION}")

    # ---------------------- 2. 编译 Kernel 二进制 ----------------------
    # ccec 将 Ascend C 内核源码编译为 AI Core 可执行二进制（.o），
    # 由算子框架按 SOC_VERSION 加载执行
    set(KERNEL_OBJ ${CMAKE_CURRENT_BINARY_DIR}/${OP_NAME}.o)
    add_custom_command(
        OUTPUT ${KERNEL_OBJ}
        COMMAND ${CCEC_COMPILER}
            -c ${OP_KERNEL_DIR}/add_custom.cpp
            -o ${KERNEL_OBJ}
            -O2 -std=c++17
            -mcpu=${SOC_VERSION}
            -D__CCE_AICORE__
            -D__DAV_C500__
            -I${ASCEND_TOOLKIT_HOME}/include
            -I${ASCEND_TOOLKIT_HOME}/tools/tik/include
            -I${OP_HOST_DIR}
        DEPENDS ${OP_KERNEL_DIR}/add_custom.cpp ${OP_HOST_DIR}/add_custom_tiling.h
        COMMENT "[add_custom] ccec 编译 Kernel: add_custom.cpp -> ${OP_NAME}.o"
        VERBATIM
    )
    add_custom_target(${OP_NAME}_kernel ALL DEPENDS ${KERNEL_OBJ})

    # ---------------------- 3. 编译 Host 侧动态库 ----------------------
    # libcust_op_master.so : tiling 策略实现（op_host/add_custom.cpp）
    # libcust_op_proto.so  : 算子原型注册（op_host/add_custom_proto.cpp）
    add_library(cust_op_master SHARED ${OP_HOST_DIR}/add_custom.cpp)
    add_library(cust_op_proto  SHARED ${OP_HOST_DIR}/add_custom_proto.cpp)

    # Host 侧依赖的 CANN 框架库（tiling/register），存在则链接
    find_library(TILING_LIB   NAMES tiling   PATHS ${ASCEND_TOOLKIT_HOME}/lib64 NO_DEFAULT_PATH)
    find_library(REGISTER_LIB NAMES register PATHS ${ASCEND_TOOLKIT_HOME}/lib64 NO_DEFAULT_PATH)

    foreach(HOST_LIB cust_op_master cust_op_proto)
        target_include_directories(${HOST_LIB} PRIVATE
            ${OP_HOST_DIR}                    # add_custom_tiling.h
            ${ASCEND_TOOLKIT_HOME}/include    # register.h、tiling/、ge/ 等
        )
        if(TILING_LIB)
            target_link_libraries(${HOST_LIB} PRIVATE ${TILING_LIB})
        endif()
        if(REGISTER_LIB)
            target_link_libraries(${HOST_LIB} PRIVATE ${REGISTER_LIB})
        endif()
    endforeach()

    # ---------------------- 4. 生成算子包配置文件 ----------------------
    set(CONFIG_INI_FILE   ${CMAKE_CURRENT_BINARY_DIR}/config.ini)
    set(VERSION_INFO_FILE ${CMAKE_CURRENT_BINARY_DIR}/version.info)
    file(WRITE ${CONFIG_INI_FILE}   "load_priority=${OP_NAME}\n")
    file(WRITE ${VERSION_INFO_FILE} "Version=${OP_PACKAGE_VERSION}\n")

    # ---------------------- 5. 组装并安装算子包 ----------------------
    # 按 CANN 自定义算子包规范拷贝到 ${ASCEND_CUSTOM_OPP_PATH}/vendors/add_custom/
    add_custom_target(${OP_NAME}_package ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory
            ${VENDOR_PACKAGE_DIR}/framework
            ${VENDOR_PACKAGE_DIR}/op_proto
            ${VENDOR_PACKAGE_DIR}/op_impl/ai_core/tbe/kernel/${SOC_VERSION}
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:cust_op_master> ${VENDOR_PACKAGE_DIR}/framework/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:cust_op_proto> ${VENDOR_PACKAGE_DIR}/op_proto/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${KERNEL_OBJ} ${VENDOR_PACKAGE_DIR}/op_impl/ai_core/tbe/kernel/${SOC_VERSION}/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CONFIG_INI_FILE} ${VERSION_INFO_FILE} ${VENDOR_PACKAGE_DIR}/
        COMMENT "[add_custom] 安装自定义算子包到: ${VENDOR_PACKAGE_DIR}"
        VERBATIM
    )
    add_dependencies(${OP_NAME}_package ${OP_NAME}_kernel cust_op_master cust_op_proto)

    message(STATUS "[add_custom] 算子包输出目录: ${VENDOR_PACKAGE_DIR}")
    message(STATUS "[add_custom] 编译后请确保运行环境已导出 ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}")
endif()
