# add_custom 算子工程顶层 CMakeLists.txt
cmake_minimum_required(VERSION 3.16.0)
project(opp)

# 1、使用 find_package 找到对应的编译库。
# ${ASCEND_CANN_PACKAGE_PATH} 为对应的 CANN 软件包路径（默认 /usr/local/Ascend/cann）
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 2、使用 npu_op_package 设置算子工程的编译产物形态。
# RUN 模式下会使用该 name 命名算子部署后的目录
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN                                       # 指定编译产物形态，[RUN|STATIC|SHARED]
    CONFIG
        ENABLE_SOURCE_PACKAGE True                 # 是否将源码打包到 run 包中
        ENABLE_BINARY_PACKAGE True                 # 是否编译 Kernel 二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/          # package 的安装位置
)

# 3、添加需要进行编译的子目录。
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)                      # 添加子目录 op_host 进行编译
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)                    # 添加子目录 op_kernel 进行编译
endif()
