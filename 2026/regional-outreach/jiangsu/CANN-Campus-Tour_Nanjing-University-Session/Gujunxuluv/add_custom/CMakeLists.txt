# add_custom 算子工程顶层 CMakeLists.txt
# 采用 CANN 8.5.0+ “算子工程编译拓展”模式：
# cmake 公共编译脚本（npu_op_* 接口）由 CANN 软件包内置提供（find_package 查找），
# 工程内无需自带 cmake/ 与打包脚本目录。
cmake_minimum_required(VERSION 3.16.0)
project(opp)

# 1、使用 find_package 找到 CANN 提供的编译库。
# ${ASCEND_CANN_PACKAGE_PATH} 为 CANN 软件包路径（由 build.sh / CMakePresets.json 传入）
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 2、使用 npu_op_package 设置算子工程的编译产物形态。
#    TYPE RUN：生成算子 run 安装包（.run）
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
    ENABLE_SOURCE_PACKAGE True     # 是否将源码打包到 run 包中
    ENABLE_BINARY_PACKAGE True     # 是否编译 Kernel 二进制（SHARED/STATIC 模式下必须为 True）
    INSTALL_PATH ${CMAKE_BINARY_DIR}/    # package 的安装位置
)

# 3、添加需要进行编译的子目录。
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
