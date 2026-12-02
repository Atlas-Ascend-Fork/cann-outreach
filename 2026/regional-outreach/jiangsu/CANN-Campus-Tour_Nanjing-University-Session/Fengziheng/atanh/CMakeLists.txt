# =============================================================================
# atanh自定义算子工程构建配置（CMakeLists.txt）
#
# 本文件将官方算子工程的构建配置（config.cmake / intf.cmake / func.cmake /
# op_host与op_kernel的CMakeLists）整合在同一个顶层CMakeLists.txt中。
#
# 构建流程：
#   1. opbuild : 将Host侧源码编译为libascend_all_ops.so，并调用CANN工具链的
#                op_build工具，生成op_proto、tiling、ops-info等中间产物；
#   2. host    : 构建算子原型库cust_opsproto_rt2.0、tiling库cust_opmaster_rt2.0
#                （含liboptiling.so软链）以及opapi（aclnn）库；
#   3. kernel  : kernel源码包安装（模型编译期动态编译）+ ccec二进制预编译（可选）；
#   4. package : 汇集自定义算子安装目录packages/vendors/<vendor>/，
#                并通过makeself打包为custom_opp_<os>_<arch>.run（见build.sh）。
#
# 用法（推荐直接使用build.sh）：
#   cmake -B build_out -DASCEND_CANN_PACKAGE_PATH=<CANN安装路径> \
#         -DASCEND_COMPUTE_UNIT=ascend910b
#   cmake --build build_out -j16
#   cmake --install build_out
# =============================================================================
cmake_minimum_required(VERSION 3.16.0)
project(opp)

# ----------------------------------------------------------------------------
# 1. 基本配置
# ----------------------------------------------------------------------------
set(CMAKE_CXX_FLAGS_DEBUG "")
set(CMAKE_CXX_FLAGS_RELEASE "")

if (NOT DEFINED vendor_name)
    set(vendor_name customize CACHE STRING "自定义算子厂商名称")
endif()
if (NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/latest CACHE PATH "CANN软件包安装路径")
endif()
if (NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
    set(ASCEND_PYTHON_EXECUTABLE python3 CACHE STRING "Python解释器")
endif()
if (NOT DEFINED ASCEND_COMPUTE_UNIT)
    # 目标AI处理器型号，须为算子原型中已通过AddConfig注册的型号子集
    set(ASCEND_COMPUTE_UNIT "ascend910b;ascend910" CACHE STRING "目标AI处理器型号（分号分隔）")
endif()
option(ENABLE_SOURCE_PACKAGE "安装kernel源码包（模型编译期动态编译）" ON)
option(ENABLE_BINARY_PACKAGE "预编译kernel二进制包（ccec直接编译）" ON)

if (CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    # 安装目录（干净的打包staging目录），打包时以其为根生成.run安装包
    set(CMAKE_INSTALL_PREFIX ${CMAKE_BINARY_DIR}/staging CACHE PATH "" FORCE)
endif()

# CANN工具链路径
set(ASCEND_TENSOR_COMPILER_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler)
set(ASCEND_CCEC_COMPILER_PATH ${ASCEND_TENSOR_COMPILER_PATH}/ccec_compiler/bin)
set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})
set(CUSTOM_COMPILE_OPTIONS "custom_compile_options.ini")
execute_process(COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
                COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS})

# op_build工具（兼容CANN 8.x与7.x两种安装布局）
set(OPBUILD_TOOL ${ASCEND_CANN_PACKAGE_PATH}/tools/opbuild/op_build)
if (NOT EXISTS ${OPBUILD_TOOL})
    set(OPBUILD_TOOL ${ASCEND_CANN_PACKAGE_PATH}/toolkit/tools/opbuild/op_build)
endif()

# ccec核函数编译器
find_program(CCEC_COMPILER ccec
    PATHS ${ASCEND_CANN_PACKAGE_PATH}/tools/ccec_compiler/bin
          ${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin
    NO_DEFAULT_PATH)
if (NOT CCEC_COMPILER)
    find_program(CCEC_COMPILER ccec)
endif()

# 获取系统信息（用于安装包命名custom_opp_<os>_<arch>.run）
function(get_system_info SYSTEM_INFO)
  if (UNIX)
    execute_process(COMMAND grep -i ^id= /etc/os-release OUTPUT_VARIABLE TEMP)
    string(REGEX REPLACE "\n|id=|ID=|\"" "" SYSTEM_NAME ${TEMP})
    set(${SYSTEM_INFO} ${SYSTEM_NAME}_${CMAKE_SYSTEM_PROCESSOR} PARENT_SCOPE)
  elseif (WIN32)
    message(STATUS "System is Windows. Only for pre-build.")
    set(${SYSTEM_INFO} unknown_win PARENT_SCOPE)
  else ()
    message(FATAL_ERROR "${CMAKE_SYSTEM_NAME} not support.")
  endif ()
endfunction()

# ----------------------------------------------------------------------------
# 2. intf_pub：公共编译/链接接口（等价于官方算子工程cmake/intf.cmake）
# ----------------------------------------------------------------------------
add_library(intf_pub INTERFACE)
target_compile_options(intf_pub INTERFACE
    -fPIC
    -fvisibility=hidden
    -fvisibility-inlines-hidden
    $<$<CONFIG:Release>:-O2>
    $<$<CONFIG:Debug>:-O0 -g>
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++11>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Debug>>:-ftrapv -fstack-check>
    $<IF:$<VERSION_GREATER:${CMAKE_C_COMPILER_VERSION},4.8.5>,-fstack-protector-strong,-fstack-protector-all>
)
target_compile_definitions(intf_pub INTERFACE
    _GLIBCXX_USE_CXX11_ABI=0
    $<$<CONFIG:Release>:_FORTIFY_SOURCE=2>
)
target_include_directories(intf_pub INTERFACE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_options(intf_pub INTERFACE
    $<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:-pie>
    $<$<CONFIG:Release>:-s>
    -Wl,-z,relro
    -Wl,-z,now
    -Wl,-z,noexecstack
)
target_link_directories(intf_pub INTERFACE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# ----------------------------------------------------------------------------
# 3. opbuild：生成op_proto/tiling/ops-info等中间产物
#    （等价于官方算子工程cmake/func.cmake中的opbuild函数）
# ----------------------------------------------------------------------------
function(opbuild)
  message(STATUS "Opbuild generating sources")
  cmake_parse_arguments(OPBUILD "" "OUT_DIR;PROJECT_NAME;ACCESS_PREFIX" "OPS_SRC" ${ARGN})
  execute_process(COMMAND ${CMAKE_CXX_COMPILER} -g -fPIC -shared -std=c++11 ${OPBUILD_OPS_SRC} -D_GLIBCXX_USE_CXX11_ABI=0
                  -I ${ASCEND_CANN_PACKAGE_PATH}/include -L ${ASCEND_CANN_PACKAGE_PATH}/lib64 -lexe_graph -lregister -ltiling_api
                  -o ${OPBUILD_OUT_DIR}/libascend_all_ops.so
                  RESULT_VARIABLE EXEC_RESULT
                  OUTPUT_VARIABLE EXEC_INFO
                  ERROR_VARIABLE  EXEC_ERROR
  )
  if (${EXEC_RESULT})
    message("build ops lib info: ${EXEC_INFO}")
    message("build ops lib error: ${EXEC_ERROR}")
    message(FATAL_ERROR "opbuild run failed!")
  endif()
  set(proj_env "")
  set(prefix_env "")
  if (NOT "${OPBUILD_PROJECT_NAME}x" STREQUAL "x")
    set(proj_env "OPS_PROJECT_NAME=${OPBUILD_PROJECT_NAME}")
  endif()
  if (NOT "${OPBUILD_ACCESS_PREFIX}x" STREQUAL "x")
    set(prefix_env "OPS_DIRECT_ACCESS_PREFIX=${OPBUILD_ACCESS_PREFIX}")
  endif()
  execute_process(COMMAND ${proj_env} ${prefix_env} ${OPBUILD_TOOL}
                          ${OPBUILD_OUT_DIR}/libascend_all_ops.so ${OPBUILD_OUT_DIR}
                  RESULT_VARIABLE EXEC_RESULT
                  OUTPUT_VARIABLE EXEC_INFO
                  ERROR_VARIABLE  EXEC_ERROR
  )
  if (${EXEC_RESULT})
    message("opbuild ops info: ${EXEC_INFO}")
    message("opbuild ops error: ${EXEC_ERROR}")
  endif()
  message(STATUS "Opbuild generating sources - done")
endfunction()

# ----------------------------------------------------------------------------
# 4. Host侧库构建
# ----------------------------------------------------------------------------
file(GLOB OPS_HOST_SRC ${CMAKE_SOURCE_DIR}/op_host/*.cpp)

opbuild(OPS_SRC ${OPS_HOST_SRC}
        OUT_DIR ${ASCEND_AUTOGEN_PATH}
        PROJECT_NAME atanh
)

# 算子原型库
add_library(cust_op_proto SHARED ${OPS_HOST_SRC} ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
target_compile_definitions(cust_op_proto PRIVATE OP_PROTO_LIB)
target_compile_options(cust_op_proto PRIVATE
        -fvisibility=hidden
)
target_link_libraries(cust_op_proto PRIVATE
        intf_pub
        exe_graph
        register
        tiling_api
        -Wl,--whole-archive
        rt2_registry
        -Wl,--no-whole-archive
)
set_target_properties(cust_op_proto PROPERTIES OUTPUT_NAME
                      cust_opsproto_rt2.0
)

# 算子tiling库
add_library(cust_optiling SHARED ${OPS_HOST_SRC})
target_compile_definitions(cust_optiling PRIVATE OP_TILING_LIB)
target_compile_options(cust_optiling PRIVATE
        -fvisibility=hidden
)
target_link_libraries(cust_optiling PRIVATE
        intf_pub
        exe_graph
        register
        tiling_api
        -Wl,--whole-archive
        rt2_registry
        -Wl,--no-whole-archive
)
set_target_properties(cust_optiling PROPERTIES OUTPUT_NAME
                      cust_opmaster_rt2.0
)

# 生成liboptiling.so软链，保证tiling库的兼容查找路径
add_custom_target(optiling_compat ALL
                  COMMAND ln -sf lib/linux/${CMAKE_SYSTEM_PROCESSOR}/$<TARGET_FILE_NAME:cust_optiling>
                          ${CMAKE_BINARY_DIR}/liboptiling.so
)

# opapi（aclnn）库：产物由opbuild生成，存在时构建
file(GLOB aclnn_src ${ASCEND_AUTOGEN_PATH}/aclnn_*.cpp)
file(GLOB aclnn_inc ${ASCEND_AUTOGEN_PATH}/aclnn_*.h)
if (aclnn_src)
    add_library(cust_opapi SHARED ${aclnn_src})
    target_link_libraries(cust_opapi PRIVATE intf_pub ascendcl nnopbase)
    install(TARGETS cust_opapi
            LIBRARY DESTINATION packages/vendors/${vendor_name}/op_api/lib)
    install(FILES ${aclnn_inc}
            DESTINATION packages/vendors/${vendor_name}/op_api/include)
endif()

install(TARGETS cust_op_proto
        LIBRARY DESTINATION packages/vendors/${vendor_name}/op_proto/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
install(FILES ${ASCEND_AUTOGEN_PATH}/op_proto.h
        DESTINATION packages/vendors/${vendor_name}/op_proto/inc)
install(TARGETS cust_optiling
        LIBRARY DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling/lib/linux/${CMAKE_SYSTEM_PROCESSOR})
install(FILES ${CMAKE_BINARY_DIR}/liboptiling.so
        DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/op_tiling)

# ----------------------------------------------------------------------------
# 5. 针对每个目标型号：ops-info配置与kernel编译
# ----------------------------------------------------------------------------
# 写入ini转json的辅助脚本（等价于官方工程cmake/util/parse_ini_to_json.py，
# 将opbuild生成的aic-<soc>-ops-info.ini转换为框架可用的json配置）
file(WRITE ${ASCEND_AUTOGEN_PATH}/parse_ini_to_json.py
"import json, sys, os
ini_file, out_file = sys.argv[1], sys.argv[2]
info = {}
op_name = \"\"
with open(ini_file) as f:
    for line in f:
        line = line.rstrip()
        if not line:
            continue
        if line.startswith(\"[\") and line.endswith(\"]\"):
            op_name = line[1:-1]
            info[op_name] = {}
        elif \"=\" in line:
            k, v = line.split(\"=\", 1)
            k1, k2 = k.split(\".\", 1)
            info[op_name].setdefault(k1, {})[k2] = v
if not op_name:
    sys.exit(\"Not find OpType in .ini file.\")
os.makedirs(os.path.dirname(os.path.realpath(out_file)), exist_ok=True)
with open(out_file, \"w\") as f:
    json.dump(info, f, sort_keys=True, indent=4, separators=(\",\", \":\"))
print(\"Compile op info cfg successfully.\")
"
)

foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
    # 5.1 生成aic-<soc>-ops-info.json
    set(OPS_INFO_INI ${ASCEND_AUTOGEN_PATH}/aic-${compute_unit}-ops-info.ini)
    set(OPS_INFO_JSON_DIR ${CMAKE_BINARY_DIR}/op_kernel/tbe/op_info_cfg/ai_core/${compute_unit})
    set(OPS_INFO_JSON ${OPS_INFO_JSON_DIR}/aic-${compute_unit}-ops-info.json)
    add_custom_command(OUTPUT ${OPS_INFO_JSON}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${OPS_INFO_JSON_DIR}
        COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${ASCEND_AUTOGEN_PATH}/parse_ini_to_json.py
                ${OPS_INFO_INI} ${OPS_INFO_JSON}
        DEPENDS ${OPS_INFO_INI} ${ASCEND_AUTOGEN_PATH}/parse_ini_to_json.py
        COMMENT "Generating aic-${compute_unit}-ops-info.json"
    )
    add_custom_target(ops_info_gen_${compute_unit} ALL DEPENDS ${OPS_INFO_JSON})
    install(FILES ${OPS_INFO_JSON}
            DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/config/${compute_unit})

    # 5.2 kernel二进制预编译（ccec直接编译，产物安装到kernel/<soc>/目录）
    if (ENABLE_BINARY_PACKAGE)
        if (compute_unit STREQUAL "ascend910b")
            set(ccec_arch_flags --cce-aicore-arch=dav-c220-cube)
        elseif (compute_unit STREQUAL "ascend910")
            set(ccec_arch_flags --cce-aicore-arch=dav-c100)
        elseif (compute_unit STREQUAL "ascend310p")
            set(ccec_arch_flags --cce-aicore-arch=dav-m200 -mllvm -cce-aicore-fp-ceiling=2)
        elseif (compute_unit STREQUAL "ascend310b")
            set(ccec_arch_flags --cce-aicore-arch=dav-m300)
        else()
            message(FATAL_ERROR "Unsupported compute unit: ${compute_unit}")
        endif()
        set(KERNEL_BIN_DIR ${CMAKE_BINARY_DIR}/op_kernel/binary/${compute_unit})
        set(KERNEL_OBJ ${KERNEL_BIN_DIR}/atanh_entry.o)
        add_custom_command(OUTPUT ${KERNEL_OBJ}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${KERNEL_BIN_DIR}
            COMMAND ${CCEC_COMPILER} -c -O2 --cce-aicore-only
                    -mllvm -cce-aicore-function-stack-size=16000
                    -mllvm -cce-aicore-record-overflow=false
                    -std=c++17 ${ccec_arch_flags}
                    -I ${ASCEND_CANN_PACKAGE_PATH}/tools/ascendc
                    -I ${ASCEND_CANN_PACKAGE_PATH}/include
                    -DDTYPE_X=__half -DDTYPE_Z=__half
                    ${CMAKE_SOURCE_DIR}/op_kernel/atanh.cpp
                    -o ${KERNEL_OBJ}
            DEPENDS ${CMAKE_SOURCE_DIR}/op_kernel/atanh.cpp
            COMMENT "ccec compiling atanh kernel for ${compute_unit}"
            VERBATIM
        )
        add_custom_target(kernel_${compute_unit} ALL DEPENDS ${KERNEL_OBJ})
        install(FILES ${KERNEL_OBJ}
                DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/kernel/${compute_unit})
    endif()

    # 5.3 kernel源码包安装（模型编译期动态编译）
    if (ENABLE_SOURCE_PACKAGE)
        file(GLOB KERNEL_FILES
             ${CMAKE_SOURCE_DIR}/op_kernel/*.cpp
             ${CMAKE_SOURCE_DIR}/op_kernel/*.h
        )
        install(FILES ${KERNEL_FILES}
                DESTINATION packages/vendors/${vendor_name}/op_impl/ai_core/tbe/${vendor_name}_impl/dynamic)
    endif()
endforeach()

# ----------------------------------------------------------------------------
# 6. 打包脚本与版本信息
# ----------------------------------------------------------------------------
# 复制安装/升级脚本并替换其中的厂商名称
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/package_scripts/install.sh ${CMAKE_BINARY_DIR}/package_scripts/upgrade.sh
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/package_scripts
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/package_scripts/install.sh
    COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_SOURCE_DIR}/scripts/upgrade.sh ${CMAKE_BINARY_DIR}/package_scripts/upgrade.sh
    COMMAND sed -i "s/vendor_name=customize/vendor_name=${vendor_name}/g"
            ${CMAKE_BINARY_DIR}/package_scripts/install.sh ${CMAKE_BINARY_DIR}/package_scripts/upgrade.sh
    DEPENDS ${CMAKE_SOURCE_DIR}/scripts/install.sh ${CMAKE_SOURCE_DIR}/scripts/upgrade.sh
)
add_custom_target(package_scripts ALL
                  DEPENDS ${CMAKE_BINARY_DIR}/package_scripts/install.sh ${CMAKE_BINARY_DIR}/package_scripts/upgrade.sh)
install(FILES ${CMAKE_BINARY_DIR}/package_scripts/install.sh ${CMAKE_BINARY_DIR}/package_scripts/upgrade.sh
        DESTINATION .
        FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_READ)

# 生成version.info
file(WRITE ${CMAKE_BINARY_DIR}/version.info
"op_project=atanh\n"
"op_version=1.0\n"
"vendor=${vendor_name}\n")
install(FILES ${CMAKE_BINARY_DIR}/version.info
        DESTINATION packages/vendors/${vendor_name}/)
