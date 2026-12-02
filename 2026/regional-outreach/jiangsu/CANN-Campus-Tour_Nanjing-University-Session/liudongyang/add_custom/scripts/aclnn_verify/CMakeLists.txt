# aclnn_verify 构建文件：编译 add_custom 的 aclnn 单算子调用验证程序

cmake_minimum_required(VERSION 3.19.0)
project(aclnn_add_custom_verify CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN 软件包路径（可用 -DASCEND_CANN_PACKAGE_PATH=... 覆盖）----
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# ---- 自定义算子包 vendors/customize 目录
#      （运行 ./custom_opp_*.run --install-path=<path> 后得到，
#        其下含 op_api/include 与 op_api/lib）
#      可用 -DCUSTOM_OPP_PATH=... 覆盖 ----
if(NOT DEFINED CUSTOM_OPP_PATH OR CUSTOM_OPP_PATH STREQUAL "")
    set(CUSTOM_OPP_PATH "$ENV{HOME}/vendors/customize")
endif()

set(CANN_INCLUDE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CUSTOM_OPP_PATH}/op_api/include)

set(CANN_LIB
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${CUSTOM_OPP_PATH}/op_api/lib)

add_executable(aclnn_add_custom_verify main.cpp)
target_include_directories(aclnn_add_custom_verify PRIVATE ${CANN_INCLUDE})
target_link_directories(aclnn_add_custom_verify PRIVATE ${CANN_LIB})
target_link_libraries(aclnn_add_custom_verify PRIVATE acl aclnn)
