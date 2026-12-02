# =============================================================================
# gcd123 自定义算子工程（Ascend C / msopgen 流程）
#
# 用法：
#   cmake -S . -B build -DSOC_VERSION=Ascend910B1
#   cmake --build build            # 生成算子工程并编译出 custom_opp_*.run
#   cmake --build build -t install_opp   # 可选：安装到 OPP 目录
#
# 说明：
#   算子包的编译（op_host 的 tiling 库、op_kernel 的 AscendC kernel、
#   算子信息库、aclnn 接口）由 CANN 的 msopgen 生成工程 + build.sh 完成，
#   本文件只做 CMake 侧的入口封装，真正的编译逻辑与 ./build.sh 完全一致。
#   若课程模板自带 CMakeLists.txt（例如用 ascendc_kernel_cmake 做 kernel 直调），
#   直接沿用模板的 CMakeLists.txt，只替换 op_host / op_kernel 下的实现即可。
# =============================================================================
cmake_minimum_required(VERSION 3.16)
project(gcd123 LANGUAGES CXX)

# ---------------------------------------------------------------- 可配置参数
set(SOC_VERSION "Ascend910B1" CACHE STRING "目标芯片型号，例如 Ascend910B1 / Ascend310P3")
set(OP_TYPE "Gcd123" CACHE STRING "算子类型名（与 scripts/gcd123.json 中的 op 一致）")

# ---------------------------------------------------------------- 环境检查
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR
        "未检测到环境变量 ASCEND_HOME_PATH，请先执行：\n"
        "  source /usr/local/Ascend/ascend-toolkit/set_env.sh")
endif()
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")

find_program(MSOPGEN_EXEC
    NAMES msopgen
    HINTS "${ASCEND_HOME_PATH}/bin"
          "${ASCEND_HOME_PATH}/python/site-packages/bin"
          "${ASCEND_HOME_PATH}/tools/msopgen")
if(NOT MSOPGEN_EXEC)
    message(FATAL_ERROR
        "找不到 msopgen，请确认 CANN 安装完整且已 source set_env.sh\n"
        "  期望位置：${ASCEND_HOME_PATH}/bin/msopgen")
endif()

set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(GEN_DIR "${CMAKE_BINARY_DIR}/${PROJECT_NAME}_opp")
set(OP_JSON "${SRC_DIR}/scripts/gcd123.json")

message(STATUS "ASCEND_HOME_PATH : ${ASCEND_HOME_PATH}")
message(STATUS "msopgen          : ${MSOPGEN_EXEC}")
message(STATUS "SOC_VERSION      : ${SOC_VERSION}")
message(STATUS "生成工程目录     : ${GEN_DIR}")

# -------------------------------------------- 1. 生成工程 -> 替换实现 -> 编译
add_custom_target(gcd123_opp ALL
    COMMENT "=== 生成 ${OP_TYPE} 算子工程并编译 ==="
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${GEN_DIR}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${GEN_DIR}"
    COMMAND ${MSOPGEN_EXEC} gen
            -i "${OP_JSON}"
            -c "ai_core-${SOC_VERSION}"
            -lan cpp
            -out "${GEN_DIR}"
    # 生成的 op_host / op_kernel 是空实现，先清掉再放入本工程的实现，避免重复定义 OpDef
    COMMAND bash -c "rm -f ${GEN_DIR}/op_host/*.cpp ${GEN_DIR}/op_host/*.h ${GEN_DIR}/op_kernel/*.cpp ${GEN_DIR}/op_kernel/*.h"
    COMMAND ${CMAKE_COMMAND} -E copy "${SRC_DIR}/op_host/gcd123.cpp"      "${GEN_DIR}/op_host/"
    COMMAND ${CMAKE_COMMAND} -E copy "${SRC_DIR}/op_host/gcd123_tiling.h" "${GEN_DIR}/op_host/"
    COMMAND ${CMAKE_COMMAND} -E copy "${SRC_DIR}/op_kernel/gcd123.cpp"    "${GEN_DIR}/op_kernel/"
    COMMAND bash build.sh
    WORKING_DIRECTORY "${GEN_DIR}"
    USES_TERMINAL
    VERBATIM
)

# ------------------------------------------------------------ 2. 可选：安装
add_custom_target(install_opp
    COMMENT "=== 安装自定义算子包到 OPP 目录 ==="
    COMMAND bash -c "ls -1 ${GEN_DIR}/build_out/custom_opp_*.run | head -n 1 | xargs -I{} {} --quiet"
    USES_TERMINAL
    VERBATIM
)
add_dependencies(install_opp gcd123_opp)
