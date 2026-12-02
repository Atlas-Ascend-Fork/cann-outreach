cmake_minimum_required(VERSION 3.14)
project(ACLNN_EXAMPLE)

add_compile_options(-std=c++17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

add_executable(test_aclnn_addcmul
test_aclnn_addcmul.cpp)

if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

find_path(CUSTOM_OP_INCLUDE_DIR
    NAMES aclnn_addcmul.h
    PATHS
        ${ASCEND_PATH}/opp/vendors/addcmul_custom/op_api/include
        /usr/local/Ascend/opp/vendors/addcmul_custom/op_api/include
        $ENV{HOME}/Ascend/opp/vendors/addcmul_custom/op_api/include
)

if(NOT CUSTOM_OP_INCLUDE_DIR)
    message(FATAL_ERROR "未找到自定义算子头文件 aclnn_addcmul.h，请先安装算子包")
endif()
message(STATUS "自定义算子头文件目录: ${CUSTOM_OP_INCLUDE_DIR}")

find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${ASCEND_PATH}/opp/vendors/addcmul_custom/op_api/lib
        /usr/local/Ascend/opp/vendors/addcmul_custom/op_api/lib
        $ENV{HOME}/Ascend/opp/vendors/addcmul_custom/op_api/lib
)

if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "未找到自定义算子库 libcust_opapi.so，请先安装算子包")
endif()

include_directories(
    ${ASCEND_PATH}/include
    ${CUSTOM_OP_INCLUDE_DIR}
)

# 用 find_library 定位 CANN 运行时库：不同 CANN 版本布局可能是 lib64 / runtime/lib64 /
# host-libs，硬编码 lib64 绝对路径在其它布局下会直接 configure/link 失败
set(_CANN_LIB_PATHS ${ASCEND_PATH}/lib64 ${ASCEND_PATH}/runtime/lib64)
find_library(ASCENDCL_LIB ascendcl PATHS ${_CANN_LIB_PATHS})
find_library(NNOPBASE_LIB nnopbase PATHS ${_CANN_LIB_PATHS})
find_library(OPAPI_LIB opapi PATHS ${_CANN_LIB_PATHS})
if(NOT ASCENDCL_LIB OR NOT NNOPBASE_LIB OR NOT OPAPI_LIB)
    message(FATAL_ERROR "未找到 CANN 运行时库 (ascendcl/nnopbase/opapi)，请检查 ASCEND_HOME_PATH=${ASCEND_PATH}")
endif()

target_link_libraries(test_aclnn_addcmul PRIVATE
    ${CUSTOM_OP_LIBRARY}
    ${ASCENDCL_LIB}
    ${NNOPBASE_LIB}
    ${OPAPI_LIB}
)
get_filename_component(CUSTOM_OP_LIB_DIR ${CUSTOM_OP_LIBRARY} DIRECTORY)
target_link_options(test_aclnn_addcmul PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
)

install(TARGETS test_aclnn_addcmul DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
