# atanh 自定义算子 —— 顶层构建配置
#
# 构建入口：build.sh（设置 CANN 环境变量后调用 cmake + make）
#
# 依赖 CANN 安装路径，可通过 -DASCEND_HOME=<path> 覆盖；
# 默认读取环境变量 ASCEND_HOME（source set_env.sh 后导出）。

cmake_minimum_required(VERSION 3.10)
project(atanh_op LANGUAGES C CXX)

# ---------------------------------------------------------------------------
# CANN 安装路径
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME)
    if(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME $ENV{ASCEND_HOME})
    else()
        message(FATAL_ERROR
            "ASCEND_HOME is not set. Run 'source $ASCEND_PATH/set_env.sh' "
            "first, or pass -DASCEND_HOME=<ascend-toolkit path>.")
    endif()
endif()
message(STATUS "ASCEND_HOME = ${ASCEND_HOME}")

set(CANN_ASCENDC_INCLUDE ${ASCEND_HOME}/ascendc/include)
set(CANN_TILING_INCLUDE ${ASCEND_HOME}/include)

# ---------------------------------------------------------------------------
# 全局编译选项
# ---------------------------------------------------------------------------
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-fPIC)

# 构建产物统一输出到 <project>/build/{op_host,op_kernel}
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# ---------------------------------------------------------------------------
# 子目录：host 侧 tiling + 算子注册，kernel 侧 AscendC 实现
# ---------------------------------------------------------------------------
add_subdirectory(op_host)
add_subdirectory(op_kernel)

message(STATUS "atanh operator build configuration done.")
