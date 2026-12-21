add_library(op_host SHARED add_custom_op_host.cpp)
target_link_libraries(op_host PRIVATE ascendcl)