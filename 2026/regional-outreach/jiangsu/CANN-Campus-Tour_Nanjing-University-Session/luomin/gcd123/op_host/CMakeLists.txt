# =============================================================================
# op_host/CMakeLists.txt —— gcd123 Host 侧构建
# 产物: libgcd123_host.so（供昇腾 AI CPU 运行时加载，提供算子信息/tiling）
# =============================================================================
cmake_minimum_required(VERSION 3.16)

set(HOST_SRC_DIR "${CMAKE_CURRENT_LIST_DIR}")

# Host 侧源文件
set(GCD123_HOST_SOURCES
    "${HOST_SRC_DIR}/gcd123_host.cpp"
)

# ---- 生成 Host 目标 ----------------------------------------------------------
add_library(gcd123_host SHARED ${GCD123_HOST_SOURCES})

target_include_directories(gcd123_host PRIVATE
    ${HOST_SRC_DIR}
    ${CANN_INC_DIR}
)

# 应用顶层传入的编译选项
if(EXTRA_CXX_FLAGS)
    set_target_properties(gcd123_host PROPERTIES
        COMPILE_OPTIONS "${EXTRA_CXX_FLAGS}"
    )
else()
    target_compile_options(gcd123_host PRIVATE -I${CANN_INC_DIR} -D__SYRK__=0)
endif()

# 输出名称与位置
set_target_properties(gcd123_host PROPERTIES
    OUTPUT_NAME "gcd123_host"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
