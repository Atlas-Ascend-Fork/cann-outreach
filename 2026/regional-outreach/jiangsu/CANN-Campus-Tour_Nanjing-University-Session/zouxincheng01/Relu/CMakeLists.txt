# ============================================================
# Relu 算子工程根编译配置
# 由 build.sh 调用，构建 Host 侧 Tiling 库与 Kernel 侧算子二进制，
# 并打包生成自定义算子安装包 custom_opp_<os>_<arch>.run
# ============================================================

cmake_minimum_required(VERSION 3.16.0)
project(Relu)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 软件包路径：优先使用 build.sh 通过 -D 传入的值，
# 未传入时回退到环境变量 ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
endif()
if(NOT ASCEND_CANN_PACKAGE_PATH)
    message(FATAL_ERROR "请通过 -DASCEND_CANN_PACKAGE_PATH=<CANN安装路径> 或环境变量 ASCEND_HOME_PATH 指定 CANN 软件包路径")
endif()
message(STATUS "ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

# 自定义算子包 vendor 名称（部署目录 opp/vendors/<vendor_name>）
if(NOT DEFINED vendor_name)
    set(vendor_name "customize")
endif()
set(package_name ${vendor_name})

# 加载 CANN 软件包提供的编译规则（含 AscendC Kernel 编译与打包目标）
find_package(ASC REQUIRED)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
