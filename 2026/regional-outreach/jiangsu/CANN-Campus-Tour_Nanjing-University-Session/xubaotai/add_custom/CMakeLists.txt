cmake_minimum_required(VERSION 3.16)
project(add_custom CXX)

# 使用 CANN 工具链时，请在 cmake 命令行传入：
#   -DASCEND_CANN_PACKAGE_PATH=<CANN 安装目录>
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN package path")

# 编译 add_custom 算子的 AI Core kernel（ ascendc 生成 npu_model 可执行）
add_executable(add_custom
    test/main.cpp
)

target_include_directories(add_custom PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/runtime/include
    op_host
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    runtime
)

# kernel 编译：使用 CANN 的 bishengirc 工具链，实际构建请参考 README.md
# 中描述的 ascendc 脚本或 cmake_toolchain 配置。
