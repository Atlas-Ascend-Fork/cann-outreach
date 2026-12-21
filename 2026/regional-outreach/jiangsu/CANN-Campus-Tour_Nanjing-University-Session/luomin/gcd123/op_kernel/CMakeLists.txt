# =============================================================================
# op_kernel/CMakeLists.txt —— gcd123 Kernel 侧构建
# 产物: libgcd123_kernel.so（供 aclnn/op graph 加载执行）
# =============================================================================
cmake_minimum_required(VERSION 3.16)

set(KERNEL_SRC_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Kernel 源文件
set(GCD123_KERNEL_SOURCES
    "${KERNEL_SRC_DIR}/gcd123_kernel.cpp"
)

# ---- 生成 Kernel 目标 ------------------------------------------------------
add_library(gcd123_kernel SHARED ${GCD123_KERNEL_SOURCES})

target_include_directories(gcd123_kernel PRIVATE
    ${KERNEL_SRC_DIR}
    ${CANN_INC_DIR}
)

# 应用顶层传入的编译选项
if(EXTRA_CXX_FLAGS)
    set_target_properties(gcd123_kernel PROPERTIES
        COMPILE_OPTIONS "${EXTRA_CXX_FLAGS}"
    )
else()
    target_compile_options(gcd123_kernel PRIVATE -I${CANN_INC_DIR} -D__SYRK__=0)
endif()

# 输出名称与位置
set_target_properties(gcd123_kernel PROPERTIES
    OUTPUT_NAME "gcd123_kernel"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
