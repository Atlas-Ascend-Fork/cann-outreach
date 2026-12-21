set(HOST_SOURCES
    relu_host.cpp
)

add_library(relu_host SHARED ${HOST_SOURCES})

target_include_directories(relu_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_TOOLKIT_PATH}/include
    ${ASCEND_TOOLKIT_PATH}/include/extern_include
)

target_link_libraries(relu_host PRIVATE
    ascendcl
    cannrt
)

set_target_properties(relu_host PROPERTIES
    OUTPUT_NAME "relu_host"
    PREFIX "lib"
    SUFFIX ".so"
)

install(TARGETS relu_host
    LIBRARY DESTINATION lib
)