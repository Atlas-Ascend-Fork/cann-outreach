# =============================================================================
# CMakeLists.txt - top-level build configuration for the add_custom operator.
#
# The project builds a CANN custom operator from two halves:
#   * op_host/   -> host-side tiling library  (host C++ toolchain)
#   * op_kernel/ -> Ascend C device kernel    (Ascend C compiler, `bisheng`)
#
# The build is driven by build.sh, which sources the CANN environment and then
# invokes CMake. Override the toolkit location with -DASCEND_HOME=... or the
# ASCEND_HOME environment variable.
# =============================================================================

cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# 1. Locate the CANN toolkit.
# ---------------------------------------------------------------------------
if(NOT DEFINED ASCEND_HOME)
    if(DEFINED ENV{ASCEND_HOME})
        set(ASCEND_HOME "$ENV{ASCEND_HOME}")
    else()
        set(ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
message(STATUS "[add_custom] ASCEND_HOME = ${ASCEND_HOME}")

set(ASCEND_INCLUDE_DIR ${ASCEND_HOME}/include)
set(ASCEND_LIB_DIR     ${ASCEND_HOME}/lib64)

# ---------------------------------------------------------------------------
# 2. Host tiling.
# ---------------------------------------------------------------------------
add_subdirectory(op_host)

# ---------------------------------------------------------------------------
# 3. Device kernel (Ascend C).
#    Compiled with the CANN-provided Ascend C compiler (bisheng) into a .so
#    placed under <build>/opp/add_custom/.
# ---------------------------------------------------------------------------
set(KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/add_custom.cpp)
set(KERNEL_OUT ${CMAKE_BINARY_DIR}/opp/add_custom/add_custom_0d001d.so)

find_program(ASCENDC_COMPILER
    NAMES bisheng
    PATHS "${ASCEND_HOME}/tools/ccec_compiler/bin"
)
if(NOT ASCENDC_COMPILER)
    message(WARNING "[add_custom] Ascend C compiler (bisheng) not found under ${ASCEND_HOME}; "
                    "the device-kernel target will be a no-op.")
else()
    add_custom_command(
        OUTPUT  ${KERNEL_OUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/opp/add_custom
        COMMAND ${ASCENDC_COMPILER}
                -c ${KERNEL_SRC}
                -o  ${KERNEL_OUT}
                -I ${ASCEND_INCLUDE_DIR}
                --board=ascend910b
        DEPENDS ${KERNEL_SRC}
        COMMENT "Compiling Ascend C kernel add_custom"
    )
    add_custom_target(add_custom_kernel DEPENDS ${KERNEL_OUT})
endif()

# ---------------------------------------------------------------------------
# 4. Convenience target that builds both halves.
# ---------------------------------------------------------------------------
add_custom_target(add_custom_all
    DEPENDS add_custom_tiling ${add_custom_kernel_targets}
    COMMENT "Building add_custom operator (host tiling + device kernel)"
)
