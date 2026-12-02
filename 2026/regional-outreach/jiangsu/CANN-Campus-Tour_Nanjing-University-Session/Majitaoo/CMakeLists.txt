cmake_minimum_required(VERSION 3.16.0)
project(AddCustom)

# 构建配置默认值（可被命令行 -D 或 CMakePresets.json 覆盖）
set(vendor_name "customize" CACHE STRING "算子包所属厂商名称")
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "昇腾AI处理器型号")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann" CACHE PATH "CANN软件包安装路径")

# 1、使用find_package找到CANN软件包提供的ASC编译CMake modules
find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)

# 2、使用npu_op_package设置算子工程的编译产物形态（RUN=算子部署run包）
set(package_name ${vendor_name})
npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        ENABLE_SOURCE_PACKAGE True     # 是否将源码打包到run包中
        ENABLE_BINARY_PACKAGE True     # 是否编译Kernel二进制
        INSTALL_PATH ${CMAKE_BINARY_DIR}/
)

# 3、添加需要进行编译的子目录
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
    add_subdirectory(op_host)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
    add_subdirectory(op_kernel)
endif()
