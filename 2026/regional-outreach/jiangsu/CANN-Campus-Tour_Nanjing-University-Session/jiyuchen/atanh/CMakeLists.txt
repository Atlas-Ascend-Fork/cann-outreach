cmake_minimum_required(VERSION 3.16.0)
project(AtanhCustomOp)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# CANN 包路径与 SOC 版本由 build.sh 传入
set(ASCEND_CANN_PACKAGE_PATH "" CACHE PATH "CANN toolkit 安装路径")
set(SOC_VERSION "Ascend910B1" CACHE STRING "昇腾 SOC 版本")

if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}")
    message(FATAL_ERROR "请通过 -DASCEND_CANN_PACKAGE_PATH 指定 CANN 安装路径")
endif()

include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ---------------- op_host: 算子定义动态库 ----------------
add_library(atanh_host SHARED op_host/atanh.cpp)
target_link_libraries(atanh_host PRIVATE
    ascendcl
    tiling_stub
    register
    c_sec)

# ---------------- op_kernel: 设备侧算子 ----------------
# 使用 CANN 提供的 ascendc 编译流程编译 kernel
find_program(CCEC ccec HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec/bin
                              ${ASCEND_CANN_PACKAGE_PATH}/bin)
if(NOT CCEC)
    message(FATAL_ERROR "未找到 ccec 编译器, 请检查 CANN 安装")
endif()

set(KERNEL_SRC ${CMAKE_SOURCE_DIR}/op_kernel/atanh.cpp)
set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/atanh.o)
add_custom_command(OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC} -c -O1 -I${ASCEND_CANN_PACKAGE_PATH}/include
            -DSOC_VERSION=${SOC_VERSION}
            -o ${KERNEL_OBJ} ${KERNEL_SRC}
    DEPENDS ${KERNEL_SRC}
    COMMENT "编译设备侧算子: ccec ${SOC_VERSION}")
add_custom_target(kernel ALL DEPENDS ${KERNEL_OBJ})

install(FILES ${KERNEL_OBJ} DESTINATION out OPTIONAL)
install(TARGETS atanh_host DESTINATION out)
