add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_custom_o64.bin
    COMMAND bprun --ascendc ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp
            --out-dir ${CMAKE_CURRENT_BINARY_DIR}
            --ascend_config_file ${CMAKE_SOURCE_DIR}/op_host/add_custom_op_host.cpp
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/add_custom_kernel.cpp
)
add_custom_target(add_custom_kernel_bin ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_custom_o64.bin)