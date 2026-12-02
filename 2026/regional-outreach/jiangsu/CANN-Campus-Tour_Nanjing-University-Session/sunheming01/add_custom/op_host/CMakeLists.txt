# Host 侧算子库 libadd_custom.so
include_directories(${ASCEND_CANN_PACKAGE_PATH}/include)
link_directories(${ASCEND_CANN_PACKAGE_PATH}/lib64)

add_library(add_custom SHARED
    add_custom.cpp
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    tiling_stub
    c_sec
)
