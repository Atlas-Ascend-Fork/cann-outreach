# gcd123 算子工程（AscendC）顶层 CMake
#
# 说明：
#   - 本工程的算子构建 glue（kernel 编译器 ccec 参数、host 库链接）与 CANN 版本、
#     目标芯片强相关，以下 CMakeLists 为参考实现，接入正式环境时建议以
#     msOpGen 生成的工程骨架为准（将 op_kernel / op_host / test 拷贝进去即可）；
#   - 纯 C++ 逻辑测试（test/gcd123_logic_test）无 CANN 依赖，任何环境可直接编译运行。
cmake_minimum_required(VERSION 3.10.2)
project(gcd123 CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN 环境检测 ----
if(DEFINED ENV{ASCEND_HOME})
    set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME}")
else()
    set(ASCEND_HOME_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
message(STATUS "ASCEND_HOME = ${ASCEND_HOME_PATH}")

add_subdirectory(op_kernel)
add_subdirectory(op_host)

enable_testing()
add_subdirectory(test)
