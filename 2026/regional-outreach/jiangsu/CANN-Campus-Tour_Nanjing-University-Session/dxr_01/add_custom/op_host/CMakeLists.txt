# =============================================================================
# add_custom 算子 - host 侧构建配置
# 编译产物: build/lib/libadd_custom.so (opinfo + tiling)
# =============================================================================

set(OP_HOST_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_tiling.cpp
)

add_library(add_custom SHARED ${OP_HOST_SOURCES})

set_target_properties(add_custom PROPERTIES
    OUTPUT_NAME add_custom
    LIBRARY_OUTPUT_DIRECTORY ${LIB_OUTPUT_PATH}
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/include
    ${ARCH_PATH}
)

# 链接 CANN opapi 库 (opinfo 注册框架)
target_link_libraries(add_custom PRIVATE
    opapi
)
