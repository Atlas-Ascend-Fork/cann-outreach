# =============================================================================
# add_custom 自定义算子构建配置（Ascend C）
#
# 构建前必须已 source CANN 环境（CANN_HOME 已设置）：
#   source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
#
# 构建流程：
#   1. gen_opdef    : op_host/add_custom.json -> add_custom.proto / add_custom_inc.h
#   2. op_host      : 编译 Host 侧 tiling / kernel 启动代码
#   3. op_kernel    : 编译 Ascend C Kernel
#   4. 链接打包     : 生成 libcust_op_add_custom.so 并输出算子包
# =============================================================================
cmake_minimum_required(VERSION 3.13)
project(add_custom LANGUAGES C CXX)

# ---------------------------------------------------------------------------
# CANN 环境变量
# ---------------------------------------------------------------------------
if(NOT DEFINED ENV{CANN_HOME})
    message(FATAL_ERROR "CANN_HOME 未设置，请先执行: source ${CANN_HOME}/set_env.sh")
endif()
set(CANN_HOME "$ENV{CANN_HOME}" CACHE PATH "CANN 安装目录")

# 兼容 CANN 8.x（ascend-toolkit/latest 子目录）与早期版本（扁平目录）两种布局
set(ASCEND_TOOLKIT_DIR "${CANN_HOME}/ascend-toolkit/latest")
if(EXISTS "${ASCEND_TOOLKIT_DIR}/include")
    set(ASCEND_INCLUDE_DIR "${ASCEND_TOOLKIT_DIR}/include")
    set(ASCEND_LIB_DIR "${ASCEND_TOOLKIT_DIR}/lib64")
else()
    set(ASCEND_INCLUDE_DIR "${CANN_HOME}/include")
    set(ASCEND_LIB_DIR "${CANN_HOME}/lib64")
endif()
message(STATUS "ASCEND_INCLUDE_DIR = ${ASCEND_INCLUDE_DIR}")
message(STATUS "ASCEND_LIB_DIR     = ${ASCEND_LIB_DIR}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# NPU 芯片宏（910B 使用 __DAV_3510__，其他芯片按实际修改）
set(NPU_ARCH_FLAG "__DAV_3510__" CACHE STRING "NPU 芯片宏定义")

set(OP_PROTO_DIR "${CMAKE_BINARY_DIR}/op_proto")
file(MAKE_DIRECTORY ${OP_PROTO_DIR})
set(CUSTOM_OP_PACKAGE_DIR "${CMAKE_BINARY_DIR}/custom_ops/add_custom")

# ---------------------------------------------------------------------------
# 1. 生成 op_def proto 与 tiling 头文件
# ---------------------------------------------------------------------------
find_program(PYTHON_EXECUTABLE python3 REQUIRED)

add_custom_command(
    OUTPUT ${OP_PROTO_DIR}/add_custom.proto
           ${OP_PROTO_DIR}/add_custom_inc.h
    COMMAND ${CMAKE_COMMAND} -E env
        OP_JSON=${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.json
        OUT_PROTO=${OP_PROTO_DIR}/add_custom.proto
        OUT_INC=${OP_PROTO_DIR}/add_custom_inc.h
        ${PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_opdef.py
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.json
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_opdef.py
    COMMENT "Generating op_def proto and tiling header ..."
)
add_custom_target(gen_opdef
    DEPENDS ${OP_PROTO_DIR}/add_custom.proto ${OP_PROTO_DIR}/add_custom_inc.h
)

# ---------------------------------------------------------------------------
# 2. 编译 op_host（tiling 计算 + Kernel 启动）
# ---------------------------------------------------------------------------
add_library(add_custom_host_obj OBJECT op_host/add_custom.cc)
target_include_directories(add_custom_host_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${OP_PROTO_DIR}
    ${ASCEND_INCLUDE_DIR}
)
target_compile_options(add_custom_host_obj PRIVATE -fPIC -O2)
add_dependencies(add_custom_host_obj gen_opdef)

# ---------------------------------------------------------------------------
# 3. 编译 op_kernel（Ascend C Kernel）
# ---------------------------------------------------------------------------
add_library(add_custom_kernel_obj OBJECT op_kernel/add_custom.cpp)
target_include_directories(add_custom_kernel_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_INCLUDE_DIR}
)
target_compile_definitions(add_custom_kernel_obj PRIVATE ${NPU_ARCH_FLAG})
target_compile_options(add_custom_kernel_obj PRIVATE -fPIC -O2)

# ---------------------------------------------------------------------------
# 4. 链接自定义算子动态库（Host 侧与 Kernel 侧代码打入同一个 .so）
# ---------------------------------------------------------------------------
add_library(cust_op_add_custom SHARED
    $<TARGET_OBJECTS:add_custom_host_obj>
    $<TARGET_OBJECTS:add_custom_kernel_obj>
)
set_target_properties(cust_op_add_custom PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "cust_op_add_custom"
)
target_include_directories(cust_op_add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_INCLUDE_DIR}
)
# CANN 运行库：acl 与 tiling API（其余 ge 运行时符号由 torch_npu 环境提供）
target_link_libraries(cust_op_add_custom PRIVATE
    ${ASCEND_LIB_DIR}/libascendcl.so
    ${ASCEND_LIB_DIR}/libtiling_api.so
)

# ---------------------------------------------------------------------------
# 5. 生成自定义算子包
#    custom_ops/add_custom/
#    ├── libcust_op_add_custom.so
#    ├── add_custom.proto
#    ├── add_custom_inc.h
#    └── add_custom.json
# ---------------------------------------------------------------------------
add_custom_target(cust_op_package ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CUSTOM_OP_PACKAGE_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:cust_op_add_custom> ${CUSTOM_OP_PACKAGE_DIR}/
    COMMAND ${CMAKE_COMMAND} -E copy ${OP_PROTO_DIR}/add_custom.proto ${CUSTOM_OP_PACKAGE_DIR}/
    COMMAND ${CMAKE_COMMAND} -E copy ${OP_PROTO_DIR}/add_custom_inc.h ${CUSTOM_OP_PACKAGE_DIR}/
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/op_host/add_custom.json ${CUSTOM_OP_PACKAGE_DIR}/
    DEPENDS cust_op_add_custom
    COMMENT "Packaging custom operator to ${CUSTOM_OP_PACKAGE_DIR} ..."
)
