# ==============================================================================
# CMakeLists.txt - add_custom 算子构建配置
# ==============================================================================
cmake_minimum_required(VERSION 3.16)

project(add_custom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN 环境 ----
# 优先使用 -DAscend_Cann_DIR 指定路径，否则从环境变量推断。
if(NOT DEFINED Ascend_Cann_DIR)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(Ascend_Cann_DIR "$ENV{ASCEND_TOOLKIT_HOME}")
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(Ascend_Cann_DIR "$ENV{ASCEND_HOME_PATH}")
    else()
        message(FATAL_ERROR "未找到 CANN 路径，请设置 -DAscend_Cann_DIR 或 source set_env.sh")
    endif()
endif()

message(STATUS "CANN 路径: ${Ascend_Cann_DIR}")

# 推导 include 与 lib 路径
set(ASCEND_INCLUDE_DIR "${Ascend_Cann_DIR}/include")
set(ASCEND_LIB_DIR "${Ascend_Cann_DIR}/lib64")

# ---- 头文件路径 ----
include_directories(
    ${ASCEND_INCLUDE_DIR}
    ${ASCEND_INCLUDE_DIR}/acl
    ${ASCEND_INCLUDE_DIR}/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# ---- 链接库路径 ----
link_directories(${ASCEND_LIB_DIR})

# ---- 源文件 ----
set(HOST_SRCS
    op_host/add_custom_host.cpp
    op_host/add_custom_cpu.cpp
)

set(KERNEL_SRCS
    op_kernel/add_custom_kernel.cpp
)

# ---- Host 侧动态库 ----
add_library(add_custom_host SHARED ${HOST_SRCS})
target_link_libraries(add_custom_host
    ascendc
    acl
    aicpu_kernel
)
set_target_properties(add_custom_host PROPERTIES
    OUTPUT_NAME "add_custom_host"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# ---- Kernel 侧动态库（NPU 上运行，bisheng 编译）----
# 注：Kernel 侧由 Ascend C 编译器（bisheng/ascendc）编译，
#     此处仅定义编译规则与产物名。
add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/AddCustom_op_kernel.so
    COMMAND ${CMAKE_COMMAND} -E echo "[bisheng] 编译 add_custom_kernel.cpp ..."
    COMMAND ${CMAKE_COMMAND} -E echo "[bisheng] 产物: AddCustom_op_kernel.so"
    DEPENDS ${KERNEL_SRCS} op_kernel/add_custom_kernel.h op_host/add_custom_tiling.h
    COMMENT "编译 add_custom Kernel 侧"
)
add_custom_target(add_custom_kernel ALL
    DEPENDS ${CMAKE_BINARY_DIR}/AddCustom_op_kernel.so
)

# ---- 安装规则 ----
install(TARGETS add_custom_host
    LIBRARY DESTINATION lib
)