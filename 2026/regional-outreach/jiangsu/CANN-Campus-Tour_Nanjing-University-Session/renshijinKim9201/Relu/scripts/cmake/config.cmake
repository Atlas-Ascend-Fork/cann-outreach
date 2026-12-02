# =============================================================================
# config.cmake —— 工程级配置
#   · CANN 安装路径
#   · vendor 名、目标 SoC、芯片架构
#   · 通用编译选项
# =============================================================================

# -----------------------------------------------------------------------------
# 1. CANN 安装路径（优先级：-D 参数 > 环境变量 ASCEND_HOME_PATH > 默认值）
# -----------------------------------------------------------------------------
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH OR ASCEND_CANN_PACKAGE_PATH STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "CANN 安装根目录")

if(NOT EXISTS "${ASCEND_CANN_PACKAGE_PATH}/include")
    message(FATAL_ERROR
            "[Relu] CANN 路径无效：${ASCEND_CANN_PACKAGE_PATH}\n"
            "        请先执行 source \$ASCEND_HOME_PATH/bin/setenv.bash，\n"
            "        或显式指定 -DASCEND_CANN_PACKAGE_PATH=/path/to/ascend-toolkit/latest")
endif()

# -----------------------------------------------------------------------------
# 2. 工程标识
# -----------------------------------------------------------------------------
# 自定义算子厂商名，安装后位于 ${ASCEND_OPP_PATH}/vendors/<vendor_name>
set(vendor_name "customize" CACHE STRING "自定义算子 vendor 名")

# 目标 SoC（可传多个，分号分隔），如 "ascend910b" / "ascend910b;ascend310p"
set(ASCEND_COMPUTE_UNIT "ascend910b" CACHE STRING "目标 SoC 列表")

# 自动生成文件目录（预留：opbuild 生成的算子原型/aclnn 接口放这里）
set(ASCEND_AUTOGEN_PATH "${CMAKE_BINARY_DIR}/autogen")
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})

# -----------------------------------------------------------------------------
# 3. 构建开关
# -----------------------------------------------------------------------------
option(ENABLE_KERNEL_COMPILE "是否编译 Ascend C Kernel 二进制" ON)

# -----------------------------------------------------------------------------
# 4. 编译选项
# -----------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "构建类型" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2 -fPIC -fvisibility=hidden")
add_compile_options(-Wall -Wno-unused-parameter)

# 安装根目录：默认 <build_out>/out（用户显式 -DCMAKE_INSTALL_PREFIX 时不覆盖）
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/out" CACHE PATH "安装根目录" FORCE)
endif()

message(STATUS "[Relu] CANN        : ${ASCEND_CANN_PACKAGE_PATH}")
message(STATUS "[Relu] vendor_name : ${vendor_name}")
message(STATUS "[Relu] compute unit: ${ASCEND_COMPUTE_UNIT}")
message(STATUS "[Relu] install     : ${CMAKE_INSTALL_PREFIX}")
