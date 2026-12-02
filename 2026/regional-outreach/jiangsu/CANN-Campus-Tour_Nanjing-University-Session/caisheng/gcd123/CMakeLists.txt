# gcd123 自定义算子工程顶层构建配置 (CANN 自定义算子 opp 工程)。
# 产出: op_proto / op_tiling / op_api 动态库与 AI Core kernel,
#       并打包为 custom_opp_<os>_<arch>.tar.gz。
cmake_minimum_required(VERSION 3.16.0)
project(gcd123_op)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- CANN 开发包路径 (优先取环境变量 ASCEND_TOOLKIT_HOME) ----
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_TOOLKIT_HOME})
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest CACHE PATH
            "Path to the installed CANN toolkit")
    endif()
endif()
set(ASCEND_TENSOR_COMPILER_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler)
set(ASCEND_CCEC_COMPILER_PATH ${ASCEND_TENSOR_COMPILER_PATH}/ccec_compiler/bin)
set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

if(NOT DEFINED vendor_name)
    set(vendor_name customize CACHE STRING "Vendor name of the custom operator package")
endif()
if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
    set(ASCEND_PYTHON_EXECUTABLE python3 CACHE STRING "Python executable used by the build")
endif()
# 目标芯片型号, 如 ascend910b4 / ascend910b / ascend310p, 由 build.sh 传入。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT ascend910b4 CACHE STRING "Target SoC version")
endif()

# ---- opbuild: 编译算子 Host 源码并生成 op_proto / aclnn 桩代码 (官方 CANN 流程) ----
function(opbuild)
    message(STATUS "Opbuild generating sources")
    cmake_parse_arguments(OPBUILD "" "OUT_DIR" "OPS_SRC" ${ARGN})
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -g -fPIC -shared -std=c++11 ${OPBUILD_OPS_SRC}
                    -D_GLIBCXX_USE_CXX11_ABI=0
                    -I ${ASCEND_CANN_PACKAGE_PATH}/include
                    -I ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
                    -L ${ASCEND_CANN_PACKAGE_PATH}/lib64 -lexe_graph -lregister -ltiling_api
                    -o ${OPBUILD_OUT_DIR}/libascend_all_ops.so
                    RESULT_VARIABLE EXEC_RESULT
                    OUTPUT_VARIABLE EXEC_INFO
                    ERROR_VARIABLE EXEC_ERROR)
    if(${EXEC_RESULT})
        message("build ops lib info: ${EXEC_INFO}")
        message("build ops lib error: ${EXEC_ERROR}")
        message(FATAL_ERROR "opbuild run failed!")
    endif()
    execute_process(COMMAND ${ASCEND_CANN_PACKAGE_PATH}/toolkit/tools/opbuild/op_build
                            ${OPBUILD_OUT_DIR}/libascend_all_ops.so ${OPBUILD_OUT_DIR}
                    RESULT_VARIABLE EXEC_RESULT
                    OUTPUT_VARIABLE EXEC_INFO
                    ERROR_VARIABLE EXEC_ERROR)
    if(${EXEC_RESULT})
        message("opbuild ops info: ${EXEC_INFO}")
        message("opbuild ops error: ${EXEC_ERROR}")
    endif()
    message(STATUS "Opbuild generating sources - done")
endfunction()

function(get_system_info SYSTEM_INFO)
    if(UNIX)
        execute_process(COMMAND grep -i ^id= /etc/os-release OUTPUT_VARIABLE TEMP)
        string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
        set(${SYSTEM_INFO} ${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR} PARENT_SCOPE)
    else()
        message(FATAL_ERROR "This project must be configured on a Linux host with CANN installed.")
    endif()
endfunction()

add_subdirectory(op_host)
add_subdirectory(op_kernel)

# ---- 打包: make package 生成 build_out/package_out/custom_opp_<os>_<arch>.tar.gz ----
get_system_info(SYSTEM_INFO)
set(CPACK_PACKAGE_NAME ${CMAKE_PROJECT_NAME})
set(CPACK_PACKAGE_FILE_NAME "custom_opp_${SYSTEM_INFO}")
set(CPACK_PACKAGE_DIRECTORY ${CMAKE_BINARY_DIR}/package_out)
set(CPACK_GENERATOR TGZ)
set(CPACK_CMAKE_GENERATOR "Unix Makefiles")
include(CPack)
