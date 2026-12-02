cmake_minimum_required(VERSION 3.16)
project(AddCustom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN Toolkit 安装路径，可用 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "CANN toolkit path")
endif()

message(STATUS "CANN package path: ${ASCEND_CANN_PACKAGE_PATH}")

# ---- 主机侧算子库（原型注册 + InferShape + Tiling）----
file(GLOB OP_HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_host/*.cpp)

add_library(add_custom_host SHARED ${OP_HOST_SRC})

target_include_directories(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

target_link_libraries(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libgraph.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libregister.so
)

# ---- 设备侧 kernel 说明 ----
# op_kernel/add_custom.cpp 需通过 CANN 工程化流程编译为 AI Core 可执行代码：
# 推荐使用 msopgen 生成自定义算子工程，将 op_host/ 与 op_kernel/ 下的文件
# 放入工程对应目录后，由工程构建系统（build.sh）自动完成 kernel 编译与部署。
