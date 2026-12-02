# add_custom 算子 —— 验证程序构建配置
#
# 编译 aclnn 单算子 API 验证程序 test_add_custom.cpp，
# 依赖已安装的算子包（$ASCEND_OPP_PATH/vendors/customize/）与 CANN 运行时。

cmake_minimum_required(VERSION 3.19.0)
project(AddCustomTest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 跳过 RPATH 设置，避免运行时找不到动态库
set(CMAKE_SKIP_RPATH TRUE)

add_executable(execute_add_op test_add_custom.cpp)

# CANN 安装路径：优先取环境变量 ASCEND_HOME_PATH，默认 /usr/local/Ascend/cann
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(CANN_INSTALL_PREFIX "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN 安装路径")
else()
    set(CANN_INSTALL_PREFIX "/usr/local/Ascend/cann" CACHE PATH "CANN 安装路径")
endif()

# 算子包路径（即 ASCEND_OPP_PATH，默认 ${CANN_INSTALL_PREFIX}/opp）
if(DEFINED ENV{ASCEND_OPP_PATH})
    set(ASCEND_OPP_PATH_VAL "$ENV{ASCEND_OPP_PATH}" CACHE PATH "算子包路径")
else()
    set(ASCEND_OPP_PATH_VAL "${CANN_INSTALL_PREFIX}/opp" CACHE PATH "算子包路径")
endif()

# 头文件搜索路径：CANN 基础头文件 + 算子包的单算子 API 头文件（aclnn_add_custom.h）
target_include_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/include
    ${ASCEND_OPP_PATH_VAL}/vendors/customize/op_api/include
)

# 库文件搜索路径
target_link_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/lib64
    ${ASCEND_OPP_PATH_VAL}/vendors/customize/op_api/lib
)

# 链接依赖库：单算子 API 库、算子基础库、ACL 运行时库
target_link_libraries(execute_add_op PRIVATE
    cust_opapi
    nnopbase
    acl_rt
)

# 构建产物输出到 scripts/build/ 目录
set_target_properties(execute_add_op PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)
