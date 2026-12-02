# aclnn 调用示例工程（独立于算子工程，要求算子 run 包已安装）
cmake_minimum_required(VERSION 3.19.0)
project(test_aclnn_relu CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# 定位 CANN 安装目录
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# 自定义算子包部署路径: $ASCEND_OPP_PATH/vendors/customize/op_api
# （默认位于 CANN 安装目录下的 opp 子目录）
if(DEFINED ENV{ASCEND_OPP_PATH})
    get_filename_component(ASCEND_OPP_PATH "$ENV{ASCEND_OPP_PATH}" ABSOLUTE)
else()
    set(ASCEND_OPP_PATH "${ASCEND_PATH}/opp")
endif()
set(OP_API_DIR "${ASCEND_OPP_PATH}/vendors/customize/op_api")
if(NOT EXISTS "${OP_API_DIR}/include/aclnn_relu.h")
    message(FATAL_ERROR
        "未找到自定义算子头文件 ${OP_API_DIR}/include/aclnn_relu.h\n"
        "请先安装算子 run 包: ./build/custom_opp_*.run")
endif()

add_executable(test_aclnn_relu test_aclnn_relu.cpp)

# 头文件: 自定义算子 aclnn 头文件 + CANN acl 头文件
target_include_directories(test_aclnn_relu PRIVATE
    "${OP_API_DIR}/include"
    "${ASCEND_PATH}/include"
)

# 依赖库: libcust_opapi.so（aclnnRelu 实现）+ acl 运行库
find_library(CUST_OPAPI_LIB cust_opapi PATHS "${OP_API_DIR}/lib" NO_DEFAULT_PATH)
find_library(ASCENDCL_LIB ascendcl PATHS "${ASCEND_PATH}/lib64" NO_DEFAULT_PATH)
find_library(NNOPBASE_LIB nnopbase PATHS "${ASCEND_PATH}/lib64" NO_DEFAULT_PATH)
find_library(OPAPI_LIB opapi PATHS "${ASCEND_PATH}/lib64" NO_DEFAULT_PATH)  # 新版 CANN 可能不存在，可不链接
if(NOT CUST_OPAPI_LIB OR NOT ASCENDCL_LIB OR NOT NNOPBASE_LIB)
    message(FATAL_ERROR "未找到依赖库: CUST_OPAPI_LIB=${CUST_OPAPI_LIB}, "
                        "ASCENDCL_LIB=${ASCENDCL_LIB}, NNOPBASE_LIB=${NNOPBASE_LIB}")
endif()

set(ACL_LIBS "${CUST_OPAPI_LIB}" "${ASCENDCL_LIB}" "${NNOPBASE_LIB}")
if(OPAPI_LIB)
    list(APPEND ACL_LIBS "${OPAPI_LIB}")
endif()
target_link_libraries(test_aclnn_relu PRIVATE ${ACL_LIBS})

# 运行期自动定位算子库
get_filename_component(CUSTOM_OP_LIB_DIR "${CUST_OPAPI_LIB}" DIRECTORY)
target_link_options(test_aclnn_relu PRIVATE "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}")
