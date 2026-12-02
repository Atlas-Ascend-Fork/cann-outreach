# op_kernel 构建配置：将 gcd123.cpp 编译为 AICore 算子二进制。
if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b4" CACHE STRING "Target SoC version")
endif()

# ARCH / os 通常由 CANN 工具链 preset 提供，本地构建取默认值。
if(NOT DEFINED ARCH)
    set(ARCH "aarch64")
endif()
if(NOT DEFINED os)
    set(os "linux")
endif()

file(GLOB KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(gcd123_kernel_obj OBJECT ${KERNEL_SRC})
target_include_directories(gcd123_kernel_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
)
target_compile_options(gcd123_kernel_obj PRIVATE
        -fno-c++-static-destructors
        -mllvm -licm-stability-only
        -Wno-deprecated-declarations
)
