# ============================================================
# Relu 算子 Host 侧编译配置
# 产物：liboptiling.so（算子原型注册、Shape 推导、Tiling 库）
# ============================================================

add_library(relu_host SHARED
    relu.cpp
)

target_include_directories(relu_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

target_link_libraries(relu_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libgraph.so
    ${ASCEND_CANN_PACKAGE_PATH}/lib64/libge_runner.so
)

target_compile_options(relu_host PRIVATE
    -fPIC
    -fno-stack-protector
)
