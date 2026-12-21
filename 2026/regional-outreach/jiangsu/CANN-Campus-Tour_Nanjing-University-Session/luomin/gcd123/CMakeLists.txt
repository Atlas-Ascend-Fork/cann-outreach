# =============================================================================
# 顶层 CMakeLists.txt —— gcd123 算子工程
# 用法:
#   mkdir build && cd build
#   cmake .. -DCANN_PATH=/usr/local/Ascend/ascend-toolkit/latest
#   make gcd123_kernel gcd123_host
# 或直接执行工程根目录下的: bash build.sh
#
# 产物:
#   libgcd123_kernel.so  —— Ascend C Kernel 算子编译产物（经 binc 转换后由
#                           aclnn 加载执行）
#   libgcd123_host.so    —— Host 侧算子信息/tiling/InferShape 动态库（供
#                           昇腾 AI CPU 运行时加载）
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN 路径 -------------------------------------------------------------
if(NOT DEFINED CANN_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(CANN_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(CANN_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        message(FATAL_ERROR "请通过 -DCANN_PATH= 指定 Ascend-toolkit 安装目录，"
                            "或设置环境变量 ASCEND_HOME_PATH")
    endif()
endif()

if(NOT EXISTS "${CANN_PATH}/include/akkernel_kernel.h")
    message(WARNING "未在 ${CANN_PATH}/include/ 下找到 akkernel_kernel.h，"
                    "请确认 CANN_PATH 指向 Ascend-toolkit 安装目录。")
endif()

set(CANN_INC_DIR "${CANN_PATH}/include")

# ---- 编译器探测：优先使用 CANN 自带 clang，其次系统编译器 -------------------
find_program(CLANG_TCC_BIN
    NAMES clang
    HINTS "${CANN_PATH}/compiler/ccec_compiler/bin" "${CANN_PATH}/llvm/bin"
    NO_DEFAULT_PATH)
find_program(CC1_TCC_BIN
    NAMES cc1
    HINTS "${CANN_PATH}/compiler/ccec_compiler/bin"
    NO_DEFAULT_PATH)

set(EXTRA_CXX_FLAGS "")
if(CLANG_TCC_BIN AND CC1_TCC_BIN)
    # 使用 CANN 自带 clang（TIK 模式），可编译含 Ascend C 模板的代码
    set(EXTRA_CXX_FLAGS
        "-nostdinc++ -std=c++17 -target aarch64-linux-gnu --sysroot=${CANN_PATH}/aarch64-linux"
        "-B${CANN_PATH}/compiler/ccec_compiler/bin -fp-style=tri"
        "-I${CANN_INC_DIR}"
        "-D__SYRK__=0 -D__CPU___=1 -D__cpu___=1"
        "-DASCEND_PLATFORM=1"
        "-DASCEND_COMPILER_CLANG=1"
        "-D_ascendc__ -D__hicir__=1"
        "-D__ascend_clang__")
    # 不同 CANN 版本宏略有差异，同时保留常见旧宏以提高兼容性
    string(APPEND EXTRA_CXX_FLAGS " -D__ASCEND_CLANG__")
else()
    # 回退到系统编译器（仅 Host 侧可完整编译，Kernel 侧可能因缺少 Ascend C
    # 头文件而失败，此时建议使用 CANN 自带 clang 或 opgen/opbuild 工具链）
    message(WARNING "未找到 CANN 自带 clang，回退使用系统编译器；"
                    "Kernel 侧编译可能失败。建议安装完整 Ascend-toolkit。")
    set(EXTRA_CXX_FLAGS "-I${CANN_INC_DIR} -D__SYRK__=0")
endif()

# ---- Kernel 侧（op_kernel/） ----------------------------------------------
add_subdirectory(op_kernel)

# ---- Host 侧（op_host/） ---------------------------------------------------
add_subdirectory(op_host)
