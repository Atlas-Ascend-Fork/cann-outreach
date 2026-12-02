cmake_minimum_required(VERSION 3.16)

project(gcd123)

# gcd123 是标准 CANN 自定义算子工程（op_host / op_kernel 结构），
# 实际编译由 CANN 提供的 CMake 工程模板完成，此处作为顶层入口
# 委托给 scripts/build_gcd123.sh 执行。
# 也可直接运行工程根目录的 ./build.sh。

set(CMAKE_BUILD_TYPE ${CMAKE_BUILD_TYPE})
set(SCRIPT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/scripts)

add_custom_target(gcd123 ALL
    COMMAND bash ${SCRIPT_DIR}/build_gcd123.sh
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Building gcd123 custom operator via CANN"
    VERBATIM
)
