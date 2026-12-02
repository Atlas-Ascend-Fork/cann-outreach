# add_custom NPU 端到端验证测试 —— 独立构建配置
#
# 前置条件：算子包已构建并安装到 $ASCEND_HOME_PATH/opp
#   bash build.sh
#   bash build/custom_opp_*.run --install-path=$ASCEND_HOME_PATH/opp
# 再对本目录执行 cmake，即可生成 test_aclnn_add_custom 可执行文件。
#
# 说明：自定义算子 aclnn 接口（aclnnAddCustom*）由算子包安装后生成，
# 其头文件/库位置随 CANN 版本与安装布局略有差异，本脚本自动探测；
# 若探测失败，请按下述注释手动调整 include/link 路径。
cmake_minimum_required(VERSION 3.16.0)
project(test_aclnn_add_custom CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ASCEND_HOME_PATH OR ASCEND_HOME_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_HOME_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
endif()

set(OPP_PATH "${ASCEND_HOME_PATH}/opp")

# ---- 头文件搜索路径：CANN 基础头 + 自定义算子 aclnn 接口头（自动定位） ----
include_directories(
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/aclnn
    ${OPP_PATH}/include
)

file(GLOB_RECURSE CUSTOM_ACLNN_HEADERS "${OPP_PATH}/*aclnn_add_custom*.h")
if(CUSTOM_ACLNN_HEADERS)
    foreach(_hdr IN LISTS CUSTOM_ACLNN_HEADERS)
        get_filename_component(_dir ${_hdr} DIRECTORY)
        include_directories(${_dir})
    endforeach()
else()
    message(FATAL_ERROR
        "未在 ${OPP_PATH} 下找到 aclnn_add_custom.h。\n"
        "请先安装算子包: bash build/custom_opp_*.run --install-path=${ASCEND_HOME_PATH}/opp")
endif()

# ---- 库搜索路径：CANN 基础库 ----
link_directories(${ASCEND_HOME_PATH}/lib64)

add_executable(test_aclnn_add_custom test_aclnn_add_custom.cpp)

# 链接安装后的自定义算子 opapi 库（提供 aclnnAddCustom 实现），自动探测
file(GLOB_RECURSE CUSTOM_OPAPI_LIBS "${OPP_PATH}/*opapi*.so")
if(CUSTOM_OPAPI_LIBS)
    target_link_libraries(test_aclnn_add_custom ${CUSTOM_OPAPI_LIBS})
else()
    message(WARNING
        "未在 ${OPP_PATH} 下找到 *opapi*.so；若链接 aclnnAddCustom 失败，"
        "请按实际安装布局手动将算子 opapi 库路径加入 target_link_libraries")
endif()

target_link_libraries(test_aclnn_add_custom
    acl_op_compiler
    ascendcl
    pthread
)
