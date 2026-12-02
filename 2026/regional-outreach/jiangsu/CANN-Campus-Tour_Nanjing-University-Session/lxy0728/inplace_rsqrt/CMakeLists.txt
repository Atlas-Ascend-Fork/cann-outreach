# InplaceRsqrt 算子（AscendC）构建配置
cmake_minimum_required(VERSION 3.13.4)
project(inplace_rsqrt_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# CANN 路径探测：优先级 CMake 变量 > 环境变量 CANN_PATH > ASCEND_HOME_PATH > 默认路径
# ---------------------------------------------------------------------------
if(NOT DEFINED CANN_PATH)
  if(DEFINED ENV{CANN_PATH})
    set(CANN_PATH $ENV{CANN_PATH})
  elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(CANN_PATH $ENV{ASCEND_HOME_PATH})
  else()
    set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")
  endif()
endif()
get_filename_component(CANN_PATH "${CANN_PATH}" ABSOLUTE)
message(STATUS "Using CANN_PATH: ${CANN_PATH}")

if(NOT EXISTS "${CANN_PATH}/include")
  message(FATAL_ERROR
    "CANN toolkit not found at ${CANN_PATH}. "
    "请先 source set_env.sh，或通过 -DCANN_PATH=/path/to/cann 指定。")
endif()

set(CANN_INCLUDE_DIR "${CANN_PATH}/include")
set(CANN_LIB_DIR "${CANN_PATH}/lib64")
set(CANN_BIN_DIR "${CANN_PATH}/bin")

# Kernel 编译工具（ccec_compiler / ccexec），在常见路径中搜索
set(_CANN_COMPILER_DIR "${CANN_PATH}/tools/compiler/ascendc")
find_program(CCEC_COMPILER ccec_compiler
  PATHS "${CANN_BIN_DIR}" "${_CANN_COMPILER_DIR}" NO_DEFAULT_PATH)
find_program(CCEXEC ccexec
  PATHS "${CANN_BIN_DIR}" "${_CANN_COMPILER_DIR}" NO_DEFAULT_PATH)
if(NOT CCEC_COMPILER)
  message(WARNING
    "ccec_compiler not found under CANN_PATH=${CANN_PATH}; "
    "kernel will not be built. 请按实际 CANN 版本补充搜索路径。")
endif()

add_subdirectory(op_host)
add_subdirectory(op_kernel)
