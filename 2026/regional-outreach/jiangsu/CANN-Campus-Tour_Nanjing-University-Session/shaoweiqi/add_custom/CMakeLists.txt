cmake_minimum_required(VERSION 3.10.2)
# add_custom 算子工程构建配置
# 数学公式: z = x + y (逐元素加法)
# Shape: [N2, N1] 2 维; DataType: float16; Format: ND
project(add_custom_ops CXX)

# ==================== 环境变量检查 ====================
# 由 build.sh 通过 -D 传入; 若未传入则回退到环境变量
if(NOT DEFINED ASCEND_HOME_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
    else()
        message(FATAL_ERROR "ASCEND_HOME_PATH is not set. "
                            "请先 source CANN 环境, 例如: "
                            "source /usr/local/Ascend/ascend-toolkit/set_env.sh")
    endif()
endif()

if(NOT DEFINED TORCH_PATH)
    if(DEFINED ENV{TORCH_PATH})
        set(TORCH_PATH $ENV{TORCH_PATH})
    else()
        message(FATAL_ERROR "TORCH_PATH is not set. "
                            "请设置 PyTorch 的 cmake 前缀路径, 例如: "
                            "python3 -c \"import torch; print(torch.utils.cmake_prefix_path)\"")
    endif()
endif()

# ==================== 查找依赖 ====================
find_package(Torch REQUIRED PATHS ${TORCH_PATH}/cmake NO_DEFAULT_PATH)

# CANN 库与头文件路径
set(ASCEND_INCLUDE_PATH ${ASCEND_HOME_PATH}/include)
set(ASCEND_ASCENDC_IMPL_PATH ${ASCEND_HOME_PATH}/ascendc/impl)
set(ASCEND_LIB_PATH ${ASCEND_HOME_PATH}/lib64)

# ==================== 公共编译设置 ====================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include_directories(
    ${ASCEND_INCLUDE_PATH}
    ${ASCEND_ASCENDC_IMPL_PATH}
    ${TORCH_PATH}/include
    ${TORCH_PATH}/include/torch/csrc/api/include
)

# 链接 CANN 基础库
link_directories(${ASCEND_LIB_PATH})

# ==================== 子目录 ====================
add_subdirectory(op_host)
add_subdirectory(op_kernel)

message(STATUS "add_custom operator CMake configured.")
message(STATUS "  ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}")
message(STATUS "  TORCH_PATH       = ${TORCH_PATH}")
