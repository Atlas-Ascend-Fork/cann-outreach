# =============================================================================
# add_custom 算子测试程序构建配置
#
# 编译链接已安装到 $ASCEND_OPP_PATH/vendors/customize/ 的单算子 API 库
# （cust_opapi）以及 CANN 基础库，生成测试可执行文件 execute_add_op。
#
# 用法:
#   export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib:${LD_LIBRARY_PATH}
#   cmake -S . -B build -DCANN_INSTALL_PREFIX=${ASCEND_HOME_PATH}
#   cmake --build build --parallel 8
#   ./build/output/execute_add_op
# =============================================================================
cmake_minimum_required(VERSION 3.19)
project(AddCustomTest LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 跳过 RPATH 设置，避免运行时动态库查找问题（依赖 LD_LIBRARY_PATH）
set(CMAKE_SKIP_RPATH TRUE)

add_executable(execute_add_op main.cpp)

# CANN 安装路径（可用 -DCANN_INSTALL_PREFIX=xxx 覆盖）
set(CANN_INSTALL_PREFIX "/usr/local/Ascend/cann" CACHE PATH "CANN install path")

# 算子包 vendor 目录: 优先使用 ASCEND_OPP_PATH，否则回退到 CANN 默认位置
if(DEFINED ENV{ASCEND_OPP_PATH})
    set(OPP_VENDOR_PATH "$ENV{ASCEND_OPP_PATH}/vendors/customize" CACHE PATH "Operator package vendor path")
else()
    set(OPP_VENDOR_PATH "${CANN_INSTALL_PREFIX}/opp/vendors/customize" CACHE PATH "Operator package vendor path")
endif()

# 头文件搜索路径: CANN 公共头 + 算子包单算子 API 头（aclnn_add_custom.h）
target_include_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/include
    ${OPP_VENDOR_PATH}/op_api/include
)

# 库文件搜索路径: CANN lib64 + 算子包单算子 API 库（libcust_opapi.so）
target_link_directories(execute_add_op PRIVATE
    ${CANN_INSTALL_PREFIX}/lib64
    ${OPP_VENDOR_PATH}/op_api/lib
)

# 链接依赖库
target_link_libraries(execute_add_op PRIVATE
    cust_opapi
    nnopbase
    acl_rt
)

# 可执行文件输出目录
set_target_properties(execute_add_op PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/output
)
