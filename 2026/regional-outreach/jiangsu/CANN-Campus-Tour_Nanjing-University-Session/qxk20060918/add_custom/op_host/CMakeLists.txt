file(GLOB_RECURSE HOST_SRCS CONFIGURE_DEPENDS *.cpp)

add_library(add_custom_host SHARED ${HOST_SRCS})

target_include_directories(add_custom_host PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(add_custom_host PRIVATE
    ASCENDC_CPU_DEBUG
)

install(TARGETS add_custom_host LIBRARY DESTINATION .)
