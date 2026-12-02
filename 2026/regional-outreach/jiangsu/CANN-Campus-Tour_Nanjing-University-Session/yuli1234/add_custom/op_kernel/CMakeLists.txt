# kernel 侧：kernel 动态库（ccec 编译）
file(GLOB KERNEL_SRC_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

add_library(add_custom_kernel SHARED ${KERNEL_SRC_FILES})

target_include_directories(add_custom_kernel PRIVATE
    ${ASCEND_CANN_PACKAGE_HOME}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(add_custom_kernel PRIVATE
    -O2
    -march=${ASCEND_COMPUTE}
    --diag_warning=elf_entity_redefined_initializers
)
