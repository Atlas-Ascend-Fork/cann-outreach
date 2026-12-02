# atanh 算子验证程序构建配置（aclnn 两段式调用，NPU 真机）
#
# 说明：
#   - 依赖已安装的算子包：${ASCEND_HOME_PATH}/opp/vendors/atanh
#   - 算子包未安装时请先执行：bash build.sh -i
#   - 构建产物：./bin/test_aclnn_atanh

cmake_minimum_required(VERSION 3.14)
project(ATANH_VERIFY)

add_compile_options(-std=c++17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

add_executable(test_aclnn_atanh
test_aclnn_atanh.cpp)

if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

find_path(CUSTOM_OP_INCLUDE_DIR
    NAMES aclnn_atanh.h
    PATHS
        ${ASCEND_PATH}/opp/vendors/atanh/op_api/include
        /usr/local/Ascend/opp/vendors/atanh/op_api/include
        $ENV{HOME}/Ascend/opp/vendors/atanh/op_api/include
)

if(NOT CUSTOM_OP_INCLUDE_DIR)
    message(FATAL_ERROR "未找到自定义算子头文件 aclnn_atanh.h，请先安装算子包（bash build.sh -i）")
endif()
message(STATUS "自定义算子头文件目录: ${CUSTOM_OP_INCLUDE_DIR}")

find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${ASCEND_PATH}/opp/vendors/atanh/op_api/lib
        /usr/local/Ascend/opp/vendors/atanh/op_api/lib
        $ENV{HOME}/Ascend/opp/vendors/atanh/op_api/lib
)

if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "未找到自定义算子库 libcust_opapi.so，请先安装算子包（bash build.sh -i）")
endif()

include_directories(
    ${ASCEND_PATH}/include
    ${CUSTOM_OP_INCLUDE_DIR}
)

target_link_libraries(test_aclnn_atanh PRIVATE
    ${CUSTOM_OP_LIBRARY}
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${ASCEND_PATH}/lib64/libopapi.so
)
get_filename_component(CUSTOM_OP_LIB_DIR ${CUSTOM_OP_LIBRARY} DIRECTORY)
target_link_options(test_aclnn_atanh PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
)
