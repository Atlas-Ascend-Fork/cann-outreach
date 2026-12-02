# host 侧算子库
file(GLOB HOST_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_library(add_custom_host SHARED ${HOST_SRCS})
target_compile_definitions(add_custom_host PRIVATE)
target_link_libraries(add_custom_host PRIVATE
    $ENV{ASCEND_CANN_PACKAGE_PATH}/lib64/libregister.so
    $ENV{ASCEND_CANN_PACKAGE_PATH}/lib64/libexe_graph.so
)
