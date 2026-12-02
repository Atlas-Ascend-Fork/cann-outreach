# =============================================================================
# func.cmake —— 公共构建函数
#   · get_system_info       获取系统架构
#   · get_aicore_arch       SoC -> AI Core 架构映射
#   · add_ops_compile_options 收集 Kernel 编译选项
#   · add_ascendc_kernel_target 用 Ascend C 编译器编译 kernel 并安装
# =============================================================================

# -----------------------------------------------------------------------------
# 1. 系统架构（x86_64 / aarch64），用于包的 lib/linux/<arch> 目录
# -----------------------------------------------------------------------------
function(get_system_info OUT_VAR)
    execute_process(COMMAND uname -m
                    OUTPUT_VARIABLE sys_arch
                    OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET)
    if(NOT sys_arch)
        set(sys_arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    set(${OUT_VAR} "${sys_arch}" PARENT_SCOPE)
endfunction()

get_system_info(ASCEND_SYSTEM_INFO)

# -----------------------------------------------------------------------------
# 2. SoC -> AI Core 架构
#    dav-c220-vec : Ascend 910B / 910_93 向量核
#    dav-c100     : Ascend 910 系列
#    dav-m200-vec : Ascend 310P
# -----------------------------------------------------------------------------
set(ASCEND_ARCH_ascend910b  "dav-c220-vec")
set(ASCEND_ARCH_ascend910_93 "dav-c220-vec")
set(ASCEND_ARCH_ascend910   "dav-c100")
set(ASCEND_ARCH_ascend310p  "dav-m200-vec")

function(get_aicore_arch SOC OUT_VAR)
    set(arch "")
    if(DEFINED ASCEND_ARCH_${SOC})
        set(arch "${ASCEND_ARCH_${SOC}}")
    endif()
    if(arch STREQUAL "")
        message(WARNING "[Relu] 未知 SoC ${SOC}，按 dav-c220-vec 处理")
        set(arch "dav-c220-vec")
    endif()
    set(${OUT_VAR} "${arch}" PARENT_SCOPE)
endfunction()

# -----------------------------------------------------------------------------
# 3. Ascend C 编译器与 Kernel 头文件路径
# -----------------------------------------------------------------------------
set(CCEC_EXECUTABLE "${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin/ccec"
    CACHE FILEPATH "Ascend C 编译器（ccec）路径")

set(ASCENDC_KERNEL_INCLUDE_DIRS
    ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw
    ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/interface
    ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw/lib
)

# -----------------------------------------------------------------------------
# 4. Kernel 编译选项收集（与标准工程保持一致：先声明，后编译时统一追加）
# -----------------------------------------------------------------------------
set(OPS_COMPILE_OPTIONS "" CACHE STRING "Kernel 额外编译选项")

function(add_ops_compile_options)
    set_property(GLOBAL APPEND PROPERTY OPS_COMPILE_OPTIONS ${ARGN})
endfunction()

# -----------------------------------------------------------------------------
# 5. 编译 Ascend C Kernel
#    add_ascendc_kernel_target(<op_name> <kernel_src>)
#    产物：<build>/kernel/<soc>/<op>/<op>.o，安装到
#          packages/vendors/<vendor>/op_impl/ai_core/tbe/kernel/<soc>/<op>/
# -----------------------------------------------------------------------------
function(add_ascendc_kernel_target OP_NAME KERNEL_SRC)
    if(NOT ENABLE_KERNEL_COMPILE)
        message(STATUS "[Relu] ENABLE_KERNEL_COMPILE=OFF，跳过 kernel 编译（仅编译 Host 侧）")
        return()
    endif()

    if(NOT EXISTS "${CCEC_EXECUTABLE}")
        message(WARNING "[Relu] 未找到 Ascend C 编译器：${CCEC_EXECUTABLE}，跳过 kernel 编译。\n"
                        "        可通过 -DCCEC_EXECUTABLE=/path/to/ccec 指定。")
        return()
    endif()

    get_property(global_options GLOBAL PROPERTY OPS_COMPILE_OPTIONS)

    set(kernel_include_flags "")
    foreach(inc IN LISTS ASCENDC_KERNEL_INCLUDE_DIRS ASCEND_INCLUDE_DIRS)
        list(APPEND kernel_include_flags "-I${inc}")
    endforeach()
    # 工程内头文件：op_kernel/ 与 op_host/（tiling 数据结构）
    list(APPEND kernel_include_flags
         "-I${CMAKE_SOURCE_DIR}/op_kernel"
         "-I${CMAKE_SOURCE_DIR}/op_host")

    set(kernel_options "")
    foreach(opt IN LISTS global_options)
        list(APPEND kernel_options "${opt}")
    endforeach()

    foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
        get_aicore_arch(${compute_unit} aicore_arch)
        set(kernel_dir "${CMAKE_BINARY_DIR}/kernel/${compute_unit}/${OP_NAME}")
        set(kernel_obj "${kernel_dir}/${OP_NAME}.o")

        add_custom_command(
            OUTPUT ${kernel_obj}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${kernel_dir}
            # -xcce：按 Ascend C 语义解析 __global__ / __aicore__ 等扩展
            COMMAND ${CCEC_EXECUTABLE} -xcce -c ${KERNEL_SRC} -o ${kernel_obj}
                    --cce-aicore-arch=${aicore_arch}
                    -O2 -std=c++17
                    ${kernel_include_flags}
                    ${kernel_options}
            DEPENDS ${KERNEL_SRC}
                    ${CMAKE_SOURCE_DIR}/op_host/relu_tiling.h
            COMMENT "[Relu] 编译 Ascend C Kernel: ${OP_NAME} (${compute_unit} / ${aicore_arch})"
            VERBATIM)

        add_custom_target(${OP_NAME}_kernel_${compute_unit} ALL DEPENDS ${kernel_obj})

        install(FILES ${kernel_obj}
                DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel/${compute_unit}/${OP_NAME})
    endforeach()
endfunction()
