# add_custom 算子验证程序（ACL 单算子 API / aclnn）构建配置
cmake_minimum_required(VERSION 3.19)
project(AddCustomTest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 跳过 RPATH 设置，避免运行时找不到动态库
set(CMAKE_SKIP_RPATH TRUE)

add_executable(execute_add_op main.cpp)

# CANN 安装路径（可通过 -DCANN_INSTALL_PREFIX=... 覆盖）
if (DEFINED ENV{ASCEND_HOME_PATH})
    set(CANN_INSTALL_PREFIX $ENV{ASCEND_HOME_PATH} CACHE PATH "CANN install path")
else()
    set(CANN_INSTALL_PREFIX "/usr/local/Ascend/cann" CACHE PATH "CANN install path")
endif()

# 头文件搜索路径：CANN 基础头文件 + 算子 API 头文件
target_include_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/include
    $ENV{ASCEND_OPP_PATH}/vendors/customize/op_api/include
)

# 库文件搜索路径
target_link_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/lib64
    $ENV{ASCEND_OPP_PATH}/vendors/customize/op_api/lib
)

# 链接依赖库
target_link_libraries(execute_add_op PRIVATE
    cust_opapi
    nnopbase
    acl_rt
)

# 输出目录
set_target_properties(execute_add_op PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output
)
