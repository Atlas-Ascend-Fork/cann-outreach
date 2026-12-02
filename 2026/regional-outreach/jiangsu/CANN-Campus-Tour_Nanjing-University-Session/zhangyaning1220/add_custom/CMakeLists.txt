cmake_minimum_required(VERSION 3.16.0)
project(add_custom CXX)

set(CMAKE_BUILD_TYPE "Release")
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# CANN 套件路径：优先使用 -DASCEND_CANN_PACKAGE_PATH 传入，
# 其次使用环境变量 ASCEND_HOME_PATH，最后回退到默认安装路径。
# ---------------------------------------------------------------------------
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
  if (DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
  else()
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
  endif()
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# 目标 SoC 型号，可由 -DSOC_VERSION 覆盖（如 ascend910b4 / ascend310b 等）
if (NOT DEFINED SOC_VERSION)
  set(SOC_VERSION ascend910b4)
endif()
message(STATUS "SOC_VERSION = ${SOC_VERSION}")

include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ---------------------------------------------------------------------------
# Host 侧：编译算子定义与 tiling 实现，生成动态库
# ---------------------------------------------------------------------------
file(GLOB HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)
add_library(cust_ops SHARED ${HOST_SRC})
target_include_directories(cust_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
target_link_libraries(cust_ops PRIVATE graph register)

# ---------------------------------------------------------------------------
# Kernel 侧：调用 CANN 提供的 Ascend C 编译器（ccec）编译算子 Kernel
# ---------------------------------------------------------------------------
find_program(CCEC_COMPILER ccec
  HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
        ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bisheng_workspace/bin
  DOC "Ascend C kernel compiler")

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/*.cpp)
set(KERNEL_OUTPUT_DIR ${CMAKE_BINARY_DIR}/kernels)
file(MAKE_DIRECTORY ${KERNEL_OUTPUT_DIR})

foreach(ksrc ${KERNEL_SRC})
  get_filename_component(kname ${ksrc} NAME_WE)
  set(kout ${KERNEL_OUTPUT_DIR}/${kname}.o)
  add_custom_command(
    OUTPUT ${kout}
    COMMAND ${CMAKE_CXX_COMPILER} -c -std=c++14 -I${ASCEND_CANN_PACKAGE_PATH}/include
            -o ${kout} ${ksrc}
    COMMAND ${CCEC_COMPILER} -m kernel --soc-version=${SOC_VERSION}
            -I${ASCEND_CANN_PACKAGE_PATH}/include -o ${kout} ${ksrc}
    DEPENDS ${ksrc}
    COMMENT "Compiling Ascend C kernel ${kname} for ${SOC_VERSION}")
  list(APPEND KERNEL_OBJS ${kout})
endforeach()

add_custom_target(kernels ALL DEPENDS ${KERNEL_OBJS} cust_ops)
