cmake_minimum_required(VERSION 3.19)
project(Gcd123Test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 跳过 RPATH 设置，避免运行时找不到动态库
set(CMAKE_SKIP_RPATH TRUE)

add_executable(gcd123_test main.cpp)

set(CANN_INSTALL_PREFIX "/usr/local/Ascend/cann" CACHE PATH "CANN安装路径，请按实际环境修改")

# 头文件搜索路径：CANN 基础头文件 + msopgen 生成的单算子 API 头文件
target_include_directories(gcd123_test PRIVATE
    ${CANN_INSTALL_PREFIX}/include
    $ENV{ASCEND_OPP_PATH}/vendors/customize/op_api/include
)

# 库文件搜索路径
target_link_directories(gcd123_test PRIVATE
    ${CANN_INSTALL_PREFIX}/lib64
    $ENV{ASCEND_OPP_PATH}/vendors/customize/op_api/lib
)

# 链接依赖库
target_link_libraries(gcd123_test PRIVATE
    cust_opapi
    nnopbase
    acl_rt
)

set_target_properties(gcd123_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/output
)
