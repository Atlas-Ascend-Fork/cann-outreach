# op_host：Host 侧调用程序编译，链接 ACL 运行时
set(HOST_SRC ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

find_path(ACL_INCLUDE NAMES acl/acl.h HINTS ${ASCEND_HOME_PATH}/include)
find_library(ASCENDCL_LIBRARY NAMES ascendcl HINTS ${ASCEND_HOME_PATH}/lib64 ${ASCEND_HOME_PATH}/lib)
if(NOT ACL_INCLUDE OR NOT ASCENDCL_LIBRARY)
    message(FATAL_ERROR "未找到 ACL 头文件或 libascendcl，请检查 ASCEND_HOME_PATH")
endif()

add_executable(add_custom ${HOST_SRC})
target_include_directories(add_custom PRIVATE ${ACL_INCLUDE})
target_link_libraries(add_custom PRIVATE ${ASCENDCL_LIBRARY})
add_dependencies(add_custom add_custom_kernel)
