# ---------------------------------------------------------------------------
# add_custom 算子工程 —— 顶层 CMake 构建配置
#
# 目标 SoC 由 -DASCEND_COMPUTE_UNIT 指定（默认 ascend910b）。
# CANN 路径按以下顺序探测:
#   1. -DASCEND_CANN_PACKAGE_PATH=...
#   2. 环境变量 ASCEND_HOME_PATH
#   3. /usr/local/Ascend/ascend-toolkit/latest
# 若均未命中且未显式指定, 则以"语法检查模式"配置（仅校验源文件可解析）。
# ---------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16.0)
project(add_custom LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 算子信息: 计算核函数名（kernel 入口）与算子类型名（OpDef 注册名）。
set(OP_KERNEL_FUNC add_custom CACHE STRING "Kernel entry function name")
set(OP_TYPE_NAME AddCustom CACHE STRING "Operator type name (OpDef)")
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "Target SoC version")

# --- 探测 CANN 安装路径 -----------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/set_env.sh")
    set(ADD_CUSTOM_WITH_CANN ON)
else()
    set(ADD_CUSTOM_WITH_CANN OFF)
endif()

if(ADD_CUSTOM_WITH_CANN)
    message(STATUS "[add_custom] CANN package : ${ASCEND_CANN_PACKAGE_PATH}")
    message(STATUS "[add_custom] target SoC   : ${ASCEND_COMPUTE_UNIT}")
else()
    message(WARNING
        "[add_custom] CANN toolkit not found at '${ASCEND_CANN_PACKAGE_PATH}'. "
        "Configuring in syntax-check mode: host/kernel sources are parsed "
        "but no binary is produced. Pass -DASCEND_CANN_PACKAGE_PATH=<path> "
        "or export ASCEND_HOME_PATH to build for real.")
endif()

# --- 子目录 -----------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# --- 语法检查模式: 无 CANN 时仅验证源文件可被预处理器解析 -------------------
if(NOT ADD_CUSTOM_WITH_CANN)
    find_program(ADD_CUSTOM_CXX_COMPILER NAMES c++ g++ clang++)
    if(NOT ADD_CUSTOM_CXX_COMPILER)
        message(WARNING "[add_custom] no host C++ compiler found; syntax check skipped.")
    else()
        # kernel 源用Ascend C 扩展语法, 普通编译器无法完整解析,
        # 仅做词法/括号配平级别的轻量检查（-fsyntax-only 会因缺少
        # kernel_operator.h 而失败, 故这里只检查 host 源 + tiling 头）。
        add_custom_target(syntax_check ALL
            COMMAND ${ADD_CUSTOM_CXX_COMPILER} -fsyntax-only
                    -std=c++14
                    -I ${CMAKE_SOURCE_DIR}/op_host
                    -x c++ ${CMAKE_SOURCE_DIR}/op_host/add_custom.cpp
            DEPENDS ${CMAKE_SOURCE_DIR}/op_host/add_custom.cpp
                    ${CMAKE_SOURCE_DIR}/op_host/add_custom_tiling.h
            COMMENT "[add_custom] syntax-checking op_host sources"
            VERBATIM
        )
    endif()
endif()

message(STATUS "[add_custom] configure done (with_cann=${ADD_CUSTOM_WITH_CANN}).")