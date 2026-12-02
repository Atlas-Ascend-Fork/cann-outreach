# AddCustom (add_custom) 算子 —— Host 侧构建配置
# 产物: libadd_custom_host.so 与 tiling.json

cmake_minimum_required(VERSION 3.16)

project(add_custom_host CXX)

set(CMAKE_CXX_STANDARD 17)

# 安装路径（CANN 自定义算子标准布局）
set(op_host_lib_dir ${CMAKE_INSTALL_PREFIX}/ascendc/ops/host_ops/opskernel)
set(op_tiling_dir ${CMAKE_INSTALL_PREFIX}/ascendc/ops/host_ops/tiling)

# 头文件搜索路径
set(host_inc
    ${CMAKE_CURRENT_SOURCE_DIR}/inc
    $ENV{ASCEND_HOME_PATH}/ascendc/include
    $ENV{ASCEND_HOME_PATH}/include
)

# 库搜索路径
link_directories(
    $ENV{ASCEND_HOME_PATH}/ascendc/lib64
    $ENV{ASCEND_HOME_PATH}/lib64
)

# 由 proto 生成注册代码
set(host_proto_gen $ENV{ASCEND_HOME_PATH}/tools/ascend_system_env/bin/proto_gen)
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/proto/add_custom.proto.gen.cc
    COMMAND ${host_proto_gen}
            ${CMAKE_CURRENT_SOURCE_DIR}/proto/add_custom.proto
            --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/proto
            --cpp_out=${CMAKE_CURRENT_BINARY_DIR}/proto
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/proto/add_custom.proto
    COMMENT "proto_gen: 生成 add_custom.proto.gen.cc"
    VERBATIM
)

file(GLOB host_src ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

add_library(add_custom_host SHARED
    ${host_src}
    ${CMAKE_CURRENT_BINARY_DIR}/proto/add_custom.proto.gen.cc
)

target_include_directories(add_custom_host PRIVATE ${host_inc})
target_link_libraries(add_custom_host
    opdef
    tiling
    proto_gen
)

install(TARGETS add_custom_host LIBRARY DESTINATION ${op_host_lib_dir})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/config/tiling.json DESTINATION ${op_tiling_dir})
