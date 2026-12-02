cmake_minimum_required(VERSION 3.19.0)
project(add_custom)

# 在加载 ASC CMake modules 之前配置构建目标。
# 可通过 cmake -D 或环境变量覆盖，默认目标为 ascend910b（Atlas A2）。
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
    set(ASCEND_SOC_SERIES "ascend910b" CACHE STRING "AI processor series")
endif()
set(vendor_name "customize" CACHE STRING "Operator package vendor")

# 查找 CANN 软件包提供的 ASC CMake modules
# ${ASCEND_CANN_PACKAGE_PATH} 可由环境变量 ASCEND_HOME_PATH 传入或 cmake -D 指定
find_package(ASC REQUIRED
    HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 声明自定义算子包，编译产物形态为 .run 安装包
npu_op_package(${vendor_name}
    TYPE RUN                           # 编译产物形态：RUN/STATIC/SHARED
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
