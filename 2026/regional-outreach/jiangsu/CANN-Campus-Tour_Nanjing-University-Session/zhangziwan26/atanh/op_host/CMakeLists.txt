# op_host/CMakeLists.txt
#
# 构建 atanh 算子的 Host 侧共享库（tiling 逻辑）。
# 依赖 CANN 工具包的 include 路径，由根目录 CMakeLists.txt 统一传入。

set(ATANH_HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/atanh.cpp
)

add_library(atanh_host SHARED ${ATANH_HOST_SOURCES})

target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CANN_PACKAGE_PATH}/include
    ${CANN_PACKAGE_PATH}/include/operator
    ${CANN_PACKAGE_PATH}/include/op_common_utils
    ${CANN_PACKAGE_PATH}/include/graph
    ${CANN_PACKAGE_PATH}/include/tiling
)

# CANN 平台库
target_link_directories(atanh_host PRIVATE ${CANN_PACKAGE_PATH}/lib64)
target_link_libraries(atanh_host PRIVATE
    operator
    op_common_utils
    tiling
    register
    aicpu_utils
)

# 安装：把 Host 库放到 CANN 的 custom 算子目录，运行时被自动加载
install(TARGETS atanh_host
    LIBRARY DESTINATION lib64
)
