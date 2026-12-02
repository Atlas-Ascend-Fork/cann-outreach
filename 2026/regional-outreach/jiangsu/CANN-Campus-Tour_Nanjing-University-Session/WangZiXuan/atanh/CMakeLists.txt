cmake_minimum_required(VERSION 3.5.1)
project(atanh)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_BUILD_TYPE "Release")

# SOC_VERSION：昇腾 SoC 型号，如 Ascend910B1 / Ascend310P3
if (NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B1")
endif()

# CANN 软件包路径
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

# 加载 CANN 提供的 ascendc cmake 模块（提供 add_kernel 等接口）
find_package(ascendc REQUIRED
    PATHS ${ASCEND_CANN_PACKAGE_PATH}
    NO_DEFAULT_PATH)

# ---------- Host 侧 ----------
file(GLOB_RECURSE HOST_SRC CONFIGURE_DEPENDS "op_host/*.cpp")
add_library(atanh SHARED ${HOST_SRC})
target_include_directories(atanh PRIVATE op_host)

# ---------- Kernel 侧 ----------
add_kernel(atanh_kernel DEVICE ${SOC_VERSION} SOURCES op_kernel/atanh.cpp)
target_include_directories(atanh_kernel PRIVATE op_host)

target_link_libraries(atanh PRIVATE atanh_kernel)

# ---------- 安装 ----------
install(TARGETS atanh atanh_kernel
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib)
