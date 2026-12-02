# =============================================================================
# add_custom 自定义算子 —— 顶层构建配置
#
# 由 build.sh 调用，也可手动执行：
#     cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# 构建前请先 source CANN 环境：
#     source /usr/local/Ascend/ascend-toolkit/set_env.sh
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------- CANN 路径 -------------------------------
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR
        "ASCEND_HOME_PATH 未设置。请先 source CANN 的 set_env.sh：\n"
        "    source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()

set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
set(CANN_INCLUDE "${ASCEND_HOME}/include")
set(CANN_LIB     "${ASCEND_HOME}/lib64")

# ------------------------------- Host 侧 -------------------------------
# 编译算子注册（op_def_registry）与 tiling 实现 -> libadd_custom_host.so
file(GLOB_RECURSE OP_HOST_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(add_custom_host SHARED ${OP_HOST_SRC})

target_include_directories(add_custom_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_INCLUDE}
)

target_link_directories(add_custom_host PRIVATE ${CANN_LIB})

target_link_libraries(add_custom_host PRIVATE
    graph
    register
    platform
    tilde
    log
)

# ------------------------------- Kernel 侧 -------------------------------
# 使用 CANN 提供的 ccec 编译器将 op_kernel 编为 AI Core 目标文件 add_custom.o。
# 编译选项随 CANN 版本略有差异，详见对应版本《Ascend C 算子开发指南》。
find_program(CCEC_BIN ccec
    HINTS ${ASCEND_HOME}/compiler
    PATH_SUFFIXES bin ccec/bin
)

if(CCEC_BIN)
    add_custom_command(
        OUTPUT  ${CMAKE_BINARY_DIR}/add_custom.o
        COMMAND ${CCEC_BIN}
                -I ${CMAKE_CURRENT_SOURCE_DIR}/op_host
                --target=ascend910b
                -o ${CMAKE_BINARY_DIR}/add_custom.o
                ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp
        COMMENT "Compiling op_kernel/add_custom.cpp with ccec"
    )
    add_custom_target(add_custom_kernel ALL
        DEPENDS ${CMAKE_BINARY_DIR}/add_custom.o
    )
else()
    message(WARNING
        "ccec 未找到，跳过 Kernel 侧编译；"
        "可运行于 CPU 调试模式或按 CANN 版本手动编译 op_kernel。")
endif()
