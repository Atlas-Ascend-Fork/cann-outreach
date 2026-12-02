file(GLOB_RECURSE KERNEL_SRCS CONFIGURE_DEPENDS *.cpp)

add_library(add_custom_kernel SHARED ${KERNEL_SRCS})

target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_host
)

target_compile_definitions(add_custom_kernel PRIVATE
    ASCENDC_CPU_DEBUG
)

install(TARGETS add_custom_kernel LIBRARY DESTINATION .)
