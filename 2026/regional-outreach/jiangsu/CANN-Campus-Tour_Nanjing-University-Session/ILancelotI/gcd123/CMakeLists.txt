cmake_minimum_required(VERSION 3.16)
project(gcd123 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# CANN toolkit
# ---------------------------------------------------------------------------
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root directory")
if(ASCEND_HOME_PATH STREQUAL "")
  set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
if(NOT EXISTS "${ASCEND_HOME_PATH}/include")
  message(FATAL_ERROR
          "CANN toolkit not found under '${ASCEND_HOME_PATH}'. "
          "Source set_env.sh or pass -DASCEND_HOME_PATH=<path>.")
endif()
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

set(SOC_VERSION "ascend910b" CACHE STRING "Target SoC (ascend910b / ascend910_93)")
# Device arch consumed by ccec. 910B / 910_93 use dav-c220; adapt for other SoCs
# according to the CANN compiler documentation (e.g. -DCCE_ARCH=dav-m300).
set(CCE_ARCH "dav-c220" CACHE STRING "ccec --cce-aicore-arch value")

set(OUT_DIR ${CMAKE_BINARY_DIR}/build_out)
file(MAKE_DIRECTORY ${OUT_DIR}/op_host ${OUT_DIR}/op_kernel)

# ---------------------------------------------------------------------------
# Host side: op definition, infer shape / dtype and tiling
# ---------------------------------------------------------------------------
set(HOST_INCLUDE_DIRS
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/external
    ${ASCEND_HOME_PATH}/compiler/include
    ${CMAKE_SOURCE_DIR}/op_host)

add_library(gcd123_host SHARED op_host/gcd123.cpp)
target_include_directories(gcd123_host PRIVATE ${HOST_INCLUDE_DIRS})
target_compile_options(gcd123_host PRIVATE -O2 -Wall -Wextra)
# The GE / register symbols are provided by the runtime that loads the operator,
# so nothing needs to be linked here.
set_target_properties(gcd123_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${OUT_DIR}/op_host)

# ---------------------------------------------------------------------------
# Kernel side: AscendC device code, compiled by the CCE compiler
# ---------------------------------------------------------------------------
find_program(CCEC_EXECUTABLE NAMES ccec
             HINTS ${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin
                   ${ASCEND_HOME_PATH}/ccec/bin)
if(NOT CCEC_EXECUTABLE)
  message(WARNING "ccec not found; the kernel target will be skipped. "
                  "Fix ASCEND_HOME_PATH or add ccec to PATH.")
else()
  message(STATUS "CCEC_EXECUTABLE = ${CCEC_EXECUTABLE}")
  set(KERNEL_INCLUDE_DIRS
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib/matmul
      ${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib/activation
      ${ASCEND_HOME_PATH}/include
      ${ASCEND_HOME_PATH}/include/external)
  set(KERNEL_INCLUDE_FLAGS "")
  foreach(dir IN LISTS KERNEL_INCLUDE_DIRS)
    list(APPEND KERNEL_INCLUDE_FLAGS -I${dir})
  endforeach()

  set(KERNEL_OBJ ${CMAKE_BINARY_DIR}/gcd123_kernel.o)
  set(KERNEL_LIB ${OUT_DIR}/op_kernel/libgcd123_kernel.so)

  add_custom_command(
    OUTPUT ${KERNEL_OBJ}
    COMMAND ${CCEC_EXECUTABLE} -xcce -O2 -std=c++17 -fPIC
            --cce-aicore-arch=${CCE_ARCH}
            ${KERNEL_INCLUDE_FLAGS}
            -c ${CMAKE_SOURCE_DIR}/op_kernel/gcd123.cpp -o ${KERNEL_OBJ}
    DEPENDS ${CMAKE_SOURCE_DIR}/op_kernel/gcd123.cpp
            ${CMAKE_SOURCE_DIR}/op_host/gcd123_tiling.h
    COMMENT "Compiling AscendC kernel for ${SOC_VERSION} (${CCE_ARCH})")

  add_custom_command(
    OUTPUT ${KERNEL_LIB}
    COMMAND ${CCEC_EXECUTABLE} -shared --cce-aicore-arch=${CCE_ARCH}
            ${KERNEL_OBJ} -o ${KERNEL_LIB}
    DEPENDS ${KERNEL_OBJ}
    COMMENT "Linking ${KERNEL_LIB}")

  add_custom_target(gcd123_kernel ALL DEPENDS ${KERNEL_LIB})
endif()
