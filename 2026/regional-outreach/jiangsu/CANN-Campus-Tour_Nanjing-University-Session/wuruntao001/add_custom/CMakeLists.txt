cmake_minimum_required(VERSION 3.16.0)
project(add_custom)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 默认使用环境变量 ASCEND_HOME_PATH，未设置时使用默认安装路径
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
else()
    set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
endif()
message(STATUS "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}")

set(CANN_PACKAGE_PATH ${ASCEND_HOME_PATH})

# 头文件搜索路径
set(CANN_INCLUDE_DIRS
    ${CANN_PACKAGE_PATH}/include
    ${CANN_PACKAGE_PATH}/include/acl
    ${CANN_PACKAGE_PATH}/include/acl/acl_mdl
)

# 库文件搜索路径
link_directories(
    ${CANN_PACKAGE_PATH}/lib64
    ${CANN_PACKAGE_PATH}/lib
)

add_executable(add_custom
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom.cpp
)

target_include_directories(add_custom PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CANN_INCLUDE_DIRS}
)

target_compile_definitions(add_custom PRIVATE
    $<$<CONFIG:Debug>:ASCENDC_CPU_DEBUG>
)

target_link_libraries(add_custom PRIVATE
    ascendcl
    stdc++
)

install(TARGETS add_custom DESTINATION ${CMAKE_INSTALL_PREFIX})
