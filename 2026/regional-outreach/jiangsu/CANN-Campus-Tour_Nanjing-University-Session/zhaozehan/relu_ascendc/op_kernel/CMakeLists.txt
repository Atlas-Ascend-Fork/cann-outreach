set(KERNEL_SOURCES
    relu_kernel.cpp
)

add_library(relu_kernel SHARED ${KERNEL_SOURCES})

target_include_directories(relu_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_TOOLKIT_PATH}/include
    ${ASCEND_TOOLKIT_PATH}/include/extern_include
)

target_link_libraries(relu_kernel PRIVATE
    ascendcl
    cannrt
)

set_target_properties(relu_kernel PROPERTIES
    OUTPUT_NAME "relu_kernel"
    PREFIX "lib"
    SUFFIX ".so"
)

install(TARGETS relu_kernel
    LIBRARY DESTINATION lib
)