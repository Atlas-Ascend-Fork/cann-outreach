file(GLOB_RECURSE HOST_SRC "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(atanh_host SHARED ${HOST_SRC})
target_include_directories(atanh_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/graph
    ${ASCEND_CANN_PACKAGE_PATH}/include/runtime
    ${ASCEND_CANN_PACKAGE_PATH}/toolkit/include
)
target_link_libraries(atanh_host PRIVATE
    runtime
    ascend_protobuf
    c_sec
)

install(TARGETS atanh_host
        LIBRARY DESTINATION op_impl/built-in/ai_core/tbe/op_host)
