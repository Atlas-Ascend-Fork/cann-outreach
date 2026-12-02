# atanh 自定义算子 Host 侧构建配置
file(GLOB ATANH_CUSTOM_HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(atanh_custom_host SHARED ${ATANH_CUSTOM_HOST_SRCS})

target_include_directories(atanh_custom_host PRIVATE
    ${CANN_INCLUDE}
    ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(atanh_custom_host PRIVATE
    ${CANN_LIB}/libge_graph_base.so
    ${CANN_LIB}/libgraph.so
    ${CANN_LIB}/libtiling_base.so)

set_target_properties(atanh_custom_host PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/output)
