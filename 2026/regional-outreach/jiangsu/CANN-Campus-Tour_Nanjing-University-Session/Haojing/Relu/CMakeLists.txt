cmake_minimum_required(VERSION 3.16)
project(Relu)

# ==================== 环境配置 ====================
# CANN 软件包路径:如已配置环境变量可按需用 -DASCEND_CANN_PACKAGE_PATH=xxx 覆盖
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE PATH "CANN toolkit path")

# 加载 AscendC 算子开发编译模块(提供 ccec 编译器等)
set(CMAKE_MODULE_PATH
    ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_devkit/cmake
    ${CMAKE_MODULE_PATH})

# cpu 模式编译真实算子;Debug 构建时切换为 sim 模式(仿真器调试)
set(RUN_MODE "cpu")
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(RUN_MODE "sim")
endif()

# 厂商名:决定编译产物安装路径 packages/vendors/<vendor>/op_api/lib
set(ASCEND_VENDOR_NAME "customize" CACHE STRING "Vendor name")

# 编译产物输出目录
set(ASCEND_CUSTOM_OPP_PATH ${CMAKE_BINARY_DIR}/packages)
set(CMAKE_INSTALL_PREFIX ${ASCEND_CUSTOM_OPP_PATH})
add_compile_definitions(ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH}")

find_package(ascendc_devkit REQUIRED)
add_compile_options(-O2 -std=c++17)

# ==================== 编译目标 ====================
# op_kernel 目录:kernel 侧源码(ccec 编译为设备代码)
file(GLOB_RECURSE KERNEL_FILES op_kernel/*.cpp)
# op_host 目录:host 侧源码(g++ 编译为 CPU 代码)
file(GLOB_RECURSE HOST_FILES op_host/*.cpp)

add_library(ascendc_${ASCEND_VENDOR_NAME}_kernel_lib SHARED ${KERNEL_FILES})
add_library(ascendc_${ASCEND_VENDOR_NAME}_host_lib SHARED ${HOST_FILES})

# 安装到自定义算子包目录,运行时(ICL)从该路径加载
install(TARGETS ascendc_${ASCEND_VENDOR_NAME}_kernel_lib
                ascendc_${ASCEND_VENDOR_NAME}_host_lib
        RUNTIME DESTINATION ${ASCEND_CUSTOM_OPP_PATH}/vendors/${ASCEND_VENDOR_NAME}/op_api/lib
        LIBRARY DESTINATION ${ASCEND_CUSTOM_OPP_PATH}/vendors/${ASCEND_VENDOR_NAME}/op_api/lib)
