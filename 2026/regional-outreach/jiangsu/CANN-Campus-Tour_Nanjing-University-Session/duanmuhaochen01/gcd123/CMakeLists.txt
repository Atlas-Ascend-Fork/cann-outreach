# =============================================================================
# gcd123 - AscendC custom operator: top-level build configuration
# -----------------------------------------------------------------------------
# Self-contained build that mirrors the official CANN custom-operator flow:
#   1. Host   : compile op_host/*.cpp -> libascend_all_ops.so, run the CANN
#               `opbuild` tool to generate autogen proto/aclnn sources, then
#               build the three shared libraries shipped in the package
#               (op_proto / op_tiling / op_api).
#   2. Kernel : cross-compile op_kernel/gcd123.cpp -> gcd123.o with the
#               AscendC compiler (ccec_compiler).
#   3. Install: place everything into build/output/packages/vendors/gcd123 so
#               it can be copied to $CANN/opp/vendors/gcd123.
#
# See build.sh for the exact cmake invocation.
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(gcd123_op CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# --- Locate the CANN toolkit --------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_TOOLKIT_HOME})
    else()
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()
if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include")
    message(FATAL_ERROR
        "CANN toolkit not found at '${ASCEND_CANN_PACKAGE_PATH}'.\n"
        "Source the CANN environment first, or pass -DASCEND_CANN_PACKAGE_PATH=...")
endif()
message(STATUS "CANN toolkit : ${ASCEND_CANN_PACKAGE_PATH}")

# --- Target SoC (e.g. ascend910b1 / ascend910b2 / ascend310p3) ----------------
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b1" CACHE STRING "Target SoC version")
endif()
message(STATUS "SoC version  : ${SOC_VERSION}")

# --- Naming / output tokens ---------------------------------------------------
set(ASCEND_COMPUTE_UNIT "AscendAI")
set(vendor_name         gcd123)
set(ARCH_TOKEN          "${CMAKE_SYSTEM_PROCESSOR}")
set(ASCEND_AUTOGEN_PATH "${CMAKE_BINARY_DIR}/autogen")
set(PACKAGE_ROOT        "${CMAKE_BINARY_DIR}/output/packages/vendors/${vendor_name}")
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

# Toolkit sub-paths.
set(TK_INCLUDE ${ASCEND_CANN_PACKAGE_PATH}/include)
set(TK_LIB     ${ASCEND_CANN_PACKAGE_PATH}/lib64)
set(TK_OPBUILD ${ASCEND_CANN_PACKAGE_PATH}/tools/opbuild/op_build)
set(TK_CCEC    ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin)
set(ASCENDC_INC ${TK_INCLUDE}/cann)   # kernel include dir (may vary by version)

# =============================================================================
# Host side: opbuild generates the autogen proto/aclnn sources (configure step,
# same as the official CANN template), then the shared libraries are built.
# =============================================================================
file(GLOB HOST_SRC ${CMAKE_SOURCE_DIR}/op_host/*.cpp)
set(HOST_LIB_SO ${CMAKE_BINARY_DIR}/libascend_all_ops.so)

# 1) compile the combined host object library
execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -g -fPIC -shared -std=c++17 ${HOST_SRC}
            -D_GLIBCXX_USE_CXX11_ABI=0
            -I ${TK_INCLUDE} -I ${TK_LIB}/aclnn
            -L ${TK_LIB} -lexe_graph -lregister -ltiling_api
            -o ${HOST_LIB_SO}
    RESULT_VARIABLE _r ERROR_VARIABLE _e)
if(NOT _r EQUAL 0)
    message(FATAL_ERROR "gcd123: host library compile failed:\n${_e}")
endif()

# 2) run the opbuild tool to generate autogen proto/aclnn sources
execute_process(
    COMMAND ${TK_OPBUILD} ${HOST_LIB_SO} ${ASCEND_AUTOGEN_PATH}
    RESULT_VARIABLE _r ERROR_VARIABLE _e)
if(NOT _r EQUAL 0)
    message(FATAL_ERROR "gcd123: opbuild failed:\n${_e}")
endif()

# Generated sources are now available.
file(GLOB AUTOGEN_PROTO   ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
file(GLOB AUTOGEN_ACLNN   ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
file(GLOB AUTOGEN_ACLNN_H ${ASCEND_AUTOGEN_PATH}/aclnn_*.h)

# op_proto shared library
add_library(cust_op_proto SHARED ${HOST_SRC} ${AUTOGEN_PROTO})
target_compile_definitions(cust_op_proto PRIVATE OP_PROTO_LIB)
target_include_directories(cust_op_proto PRIVATE ${TK_INCLUDE} ${TK_LIB}/aclnn ${ASCEND_AUTOGEN_PATH})
target_link_directories(cust_op_proto PRIVATE ${TK_LIB})
target_link_libraries(cust_op_proto PRIVATE intf_pub exe_graph register tiling_api
                       "-Wl,--whole-archive" rt2_registry "-Wl,--no-whole-archive")
set_target_properties(cust_op_proto PROPERTIES OUTPUT_NAME cust_opsproto_rt2.0)

# op_tiling shared library
add_library(cust_optiling SHARED ${HOST_SRC})
target_compile_definitions(cust_optiling PRIVATE OP_TILING_LIB)
target_include_directories(cust_optiling PRIVATE ${TK_INCLUDE} ${TK_LIB}/aclnn ${ASCEND_AUTOGEN_PATH})
target_link_directories(cust_optiling PRIVATE ${TK_LIB})
target_link_libraries(cust_optiling PRIVATE intf_pub exe_graph register tiling_api
                       "-Wl,--whole-archive" rt2_registry "-Wl,--no-whole-archive")
set_target_properties(cust_optiling PROPERTIES OUTPUT_NAME cust_opmaster_rt2.0)

# op_api (aclnn) shared library
add_library(cust_opapi SHARED ${AUTOGEN_ACLNN})
target_include_directories(cust_opapi PRIVATE ${TK_INCLUDE} ${TK_LIB}/aclnn ${ASCEND_AUTOGEN_PATH})
target_link_directories(cust_opapi PRIVATE ${TK_LIB})
target_link_libraries(cust_opapi PRIVATE ascendcl nnopbase)

# =============================================================================
# Kernel side: cross-compile the AICore kernel with the AscendC compiler
# =============================================================================
set(KERNEL_SRC ${CMAKE_SOURCE_DIR}/op_kernel/gcd123.cpp)
set(KERNEL_BIN ${CMAKE_BINARY_DIR}/kernel/gcd123.o)
add_custom_command(
    OUTPUT ${KERNEL_BIN}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/kernel
    COMMAND ${TK_CCEC}/ccec_compiler
            -c ${KERNEL_SRC}
            -o ${KERNEL_BIN}
            -I ${CMAKE_SOURCE_DIR}/op_host
            -I ${ASCENDC_INC}
            --soc_version ${SOC_VERSION}
            --kernel_operator
    DEPENDS ${KERNEL_SRC}
    COMMENT "gcd123: cross-compiling AICore kernel")
add_custom_target(gcd123_kernel ALL DEPENDS ${KERNEL_BIN})

# =============================================================================
# Package: install the produced artifacts into the op package tree
# =============================================================================
install(TARGETS cust_op_proto LIBRARY DESTINATION ${PACKAGE_ROOT}/op_proto/lib/linux/${ARCH_TOKEN})
install(FILES ${ASCEND_AUTOGEN_PATH}/op_proto.h DESTINATION ${PACKAGE_ROOT}/op_proto/inc)
install(TARGETS cust_optiling LIBRARY DESTINATION ${PACKAGE_ROOT}/op_impl/ai_core/tbe/op_tiling/lib/linux/${ARCH_TOKEN})
install(TARGETS cust_opapi LIBRARY DESTINATION ${PACKAGE_ROOT}/op_api/lib)
install(FILES ${AUTOGEN_ACLNN_H} DESTINATION ${PACKAGE_ROOT}/op_api/include)
install(FILES ${KERNEL_BIN} DESTINATION ${PACKAGE_ROOT}/op_impl/ai_core/tbe/ascendc/kernel/${SOC_VERSION})

# A minimal ops_info.json describing the registered operator.
file(WRITE ${CMAKE_BINARY_DIR}/ops_info.json
"[\n"
"  {\n"
"    \"op_name\": \"gcd123\",\n"
"    \"version\": \"1.0\",\n"
"    \"vendor\": \"${vendor_name}\",\n"
"    \"compute_unit\": \"${ASCEND_COMPUTE_UNIT}\",\n"
"    \"support_socs\": [\"${SOC_VERSION}\"],\n"
"    \"inputs\": [\n"
"      {\"name\": \"self\", \"dtype\": \"float16\", \"format\": \"ND\"},\n"
"      {\"name\": \"other\", \"dtype\": \"float16\", \"format\": \"ND\"}\n"
"    ],\n"
"    \"outputs\": [\n"
"      {\"name\": \"out\", \"dtype\": \"float16\", \"format\": \"ND\"}\n"
"    ]\n"
"  }\n"
"]\n")
install(FILES ${CMAKE_BINARY_DIR}/ops_info.json DESTINATION ${PACKAGE_ROOT}/op_info)

message(STATUS "gcd123: package installs to ${PACKAGE_ROOT}")
