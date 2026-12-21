if(NOT EXISTS "${OP_PROJECT}/op_kernel/add_custom.cpp")
    message(FATAL_ERROR "Unexpected msopgen op_kernel template")
endif()
configure_file(add_custom.cpp "${OP_PROJECT}/op_kernel/add_custom.cpp" COPYONLY)
configure_file("${CMAKE_SOURCE_DIR}/op_kernel/add_custom_tiling.h"
               "${OP_PROJECT}/op_kernel/add_custom_tiling.h" COPYONLY)
