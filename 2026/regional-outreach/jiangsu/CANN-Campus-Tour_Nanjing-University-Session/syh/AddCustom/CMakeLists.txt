# add_custom 自定义算子工程顶层 CMakeLists（CANN 8.0 自定义算子工程模板）
# 说明：msopgen gen 会按 CANN 版本生成精确版本；此处为模板参考。
#       依赖 CANN 内部 cmake/ 目录（config.cmake / func.cmake / intf.cmake / makeself.cmake / util/），
#       该目录由 msopgen gen 生成，不随源码手写。
cmake_minimum_required(VERSION 3.19.0)
project(custom_add_custom)

# CANN 路径：优先取 CMakePresets.json 的 ASCEND_CANN_PACKAGE_PATH，否则回退环境变量 ASCEND_HOME_PATH
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    endif()
endif()
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    message(FATAL_ERROR "ASCEND_CANN_PACKAGE_PATH 未设置：请在 CMakePresets.json 中配置 CANN 安装路径")
endif()
set(ASCEND_HOME_PATH ${ASCEND_CANN_PACKAGE_PATH}/ascend-toolkit/latest)
message(STATUS "ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")

# 引入 CANN 内部编译脚本（由 msopgen gen 生成于本目录 cmake/ 下）
set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_LIST_DIR}/cmake ${CMAKE_MODULE_PATH})
include(cmake/config.cmake)

# 依次编译 kernel 侧与 host 侧，最终打包为 custom_opp_<os>_<arch>.run
add_subdirectory(op_kernel)
add_subdirectory(op_host)
