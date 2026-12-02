cmake_minimum_required(VERSION 3.16)
project(add_custom NONE)

# ---------------------------------------------------------------------------
# Ascend 工具链配置
# 前提: 已执行 source scripts/init_env.sh
#       （或手动导出 ASCEND_HOME_PATH）
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    message(FATAL_ERROR
        "未设置 ASCEND_HOME_PATH。请先执行: source scripts/init_env.sh")
endif()

# 目标平台: ascend910b（910 系列）/ ascend310p（310 系列）
set(ASCEND_PLATFORM "ascend910b" CACHE STRING "目标 Ascend 平台")

# 定位 ccec（昇腾 C 编译器）
find_program(CCEC ccec PATHS
    "${ASCEND_HOME_PATH}/tools/ccec/bin"
    "${ASCEND_HOME_PATH}/tools/ccec"
    NO_DEFAULT_PATH)
if(NOT CCEC)
    find_program(CCEC ccec)
endif()
if(NOT CCEC)
    message(FATAL_ERROR "未找到 ccec（昇腾 C 编译器），请确认 CANN 已安装并加载环境变量")
endif()

set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/add_custom.o)
set(KERNEL_SO  ${CMAKE_BINARY_DIR}/libadd_custom.so)

add_custom_command(
    OUTPUT ${KERNEL_SO}
    COMMAND ${CCEC} -c ${KERNEL_SRC}
        -o ${KERNEL_OBJ}
        -D__DAV_C__
        -DCONFIG_PLATFORM=${ASCEND_PLATFORM}
        -I${ASCEND_HOME_PATH}/include
        -I${ASCEND_HOME_PATH}/ascendc/include
        -I${ASCEND_HOME_PATH}/kernelsrc/common
        -I${CMAKE_CURRENT_SOURCE_DIR}/op_host
    COMMAND ${CCEC} -shared ${KERNEL_OBJ} -o ${KERNEL_SO}
    DEPENDS
        ${KERNEL_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom_tiling.h
    COMMENT "ccec: 编译并链接 add_custom -> ${KERNEL_SO}"
    VERBATIM)

add_custom_target(add_custom ALL DEPENDS ${KERNEL_SO})
