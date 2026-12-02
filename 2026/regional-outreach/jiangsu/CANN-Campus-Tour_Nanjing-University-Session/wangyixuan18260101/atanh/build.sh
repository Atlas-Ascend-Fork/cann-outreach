#!/bin/bash
# =============================================================================
# build.sh —— Atanh 算子工程构建入口脚本
#
# 功能：
#   1. 解析并校验构建环境（CANN 软件包路径、目标芯片、cmake）
#   2. 调用 CMake 配置并编译，生成：
#        - op_host  : liboptiling.so（Host 侧 tiling 动态库）
#        - op_kernel: atanh.o       （Ascend C Kernel 目标文件，按 SoC 编译）
#   3. 将编译产物按自定义算子库标准目录布局打包为安装包：
#        build_out/custom_opp_<os>_<arch>.run
#
# 用法：
#   bash build.sh                              # 使用默认 CANN 路径 /usr/local/Ascend/ascend-toolkit/latest
#   bash build.sh <CANN软件包路径>             # 指定 CANN 软件包路径
#   SOC_VERSION=Ascend310P3 bash build.sh      # 指定目标芯片（可通过环境变量覆盖）
#
# 前置条件：
#   - 已安装 CANN 8.0 及以上软件包，并已执行其 set_env.sh（可选，未执行时可用路径参数）
#   - 已安装 cmake（>= 3.10）、g++、make
# =============================================================================

set -e

CUR_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${CUR_DIR}/build"
OUT_DIR="${CUR_DIR}/build_out"

# ---- 1. 确定 CANN 软件包路径 ------------------------------------------------
if [ -n "${1:-}" ]; then
    CANN_PATH="$1"
elif [ -n "${ASCEND_CANN_PACKAGE_PATH:-}" ]; then
    CANN_PATH="${ASCEND_CANN_PACKAGE_PATH}"
elif [ -n "${ASCEND_TOOLKIT_HOME:-}" ]; then
    CANN_PATH="${ASCEND_TOOLKIT_HOME}"
else
    CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"
fi

if [ ! -d "${CANN_PATH}" ]; then
    echo "[ERROR] CANN 软件包路径不存在: ${CANN_PATH}"
    echo "        请检查安装位置，或显式指定: bash build.sh <CANN软件包路径>"
    exit 1
fi
# 若传入的是 ascend 根目录（含 ascend-toolkit 子目录），则自动定位到 toolkit 目录
if [ -d "${CANN_PATH}/ascend-toolkit" ] && [ ! -d "${CANN_PATH}/ops" ]; then
    CANN_PATH="${CANN_PATH}/ascend-toolkit"
fi
echo "[INFO] CANN 软件包路径: ${CANN_PATH}"

# ---- 2. 确定目标芯片 --------------------------------------------------------
SOC_VERSION="${SOC_VERSION:-Ascend910B3}"
echo "[INFO] 目标芯片: ${SOC_VERSION}"

# ---- 3. 构建工具检查 --------------------------------------------------------
if ! command -v cmake >/dev/null 2>&1; then
    echo "[ERROR] 未检测到 cmake，请先安装（要求 >= 3.10）。"
    exit 1
fi
if [ ! -x "${CANN_PATH}/compiler/ccec_compiler/bin/ccec_compiler" ]; then
    echo "[ERROR] 未找到 Ascend C 编译器: ${CANN_PATH}/compiler/ccec_compiler/bin/ccec_compiler"
    echo "        请确认 CANN 软件包完整安装，或改用正确路径。"
    exit 1
fi

# ---- 4. CMake 配置与编译 ----------------------------------------------------
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "[INFO] 开始 CMake 配置与编译 ..."
cmake -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${CANN_PATH}" \
      -DSOC_VERSION="${SOC_VERSION}" \
      "${CUR_DIR}"

NUM_CORES=$(nproc 2>/dev/null || echo 4)
make -j "${NUM_CORES}"

# ---- 5. 校验编译产物 --------------------------------------------------------
TILING_SO="${BUILD_DIR}/op_tiling/lib/liboptiling.so"
KERNEL_OBJ="${BUILD_DIR}/op_impl/ai_core/tbe/kernel/${SOC_VERSION}/atanh.o"

if [ ! -f "${TILING_SO}" ]; then
    echo "[ERROR] 未找到 Host 侧 tiling 库: ${TILING_SO}"
    exit 1
fi
if [ ! -f "${KERNEL_OBJ}" ]; then
    echo "[ERROR] 未找到 Kernel 目标文件: ${KERNEL_OBJ}"
    exit 1
fi
echo "[INFO] 编译产物校验通过。"

# ---- 6. 打包自定义算子安装包 -------------------------------------------------
rm -rf "${OUT_DIR}"
PKG_ROOT="${OUT_DIR}/vendors/customize"
mkdir -p "${PKG_ROOT}/framework"
mkdir -p "${PKG_ROOT}/op_impl/ai_core/tbe/kernel/${SOC_VERSION}"
mkdir -p "${PKG_ROOT}/op_impl/ai_core/tbe/op_tiling/lib"

cp "${TILING_SO}"  "${PKG_ROOT}/op_impl/ai_core/tbe/op_tiling/lib/liboptiling.so"
cp "${KERNEL_OBJ}" "${PKG_ROOT}/op_impl/ai_core/tbe/kernel/${SOC_VERSION}/atanh.o"
# framework 目录：本工程未包含 AI 框架适配插件，保留空目录占位

# 生成安装包文件名所用的操作系统 / 架构标识
OS_NAME=$(uname -s | tr '[:upper:]' '[:lower:]')
if [ -f /etc/openEuler-release ]; then
    OS_NAME="openeuler"
elif [ -f /etc/os-release ]; then
    OS_NAME=$(. /etc/os-release && echo "${ID:-${OS_NAME}}")
fi
ARCH_NAME=$(uname -m)
RUN_PKG="${OUT_DIR}/custom_opp_${OS_NAME}_${ARCH_NAME}.run"

cat > "${RUN_PKG}" <<'RUN_EOF'
#!/bin/bash
# =============================================================================
# custom_opp 自定义算子安装包（Atanh）
#
# 用法:
#   ./custom_opp_<os>_<arch>.run                        # 安装到默认 OPP 算子库
#   ./custom_opp_<os>_<arch>.run --install-path=<path>  # 安装到指定路径
#
# 默认安装位置: ${ASCEND_HOME}/opp （未设置 ASCEND_HOME 时为 /usr/local/Ascend/opp）
# 安装后自定义算子位于 <安装路径>/opp/vendors/customize 目录下。
# =============================================================================
set -e

INSTALL_PATH=""
for arg in "$@"; do
    case "$arg" in
        --install-path=*)
            INSTALL_PATH="${arg#--install-path=}"
            ;;
        *)
            echo "[ERROR] 未知参数: $arg"
            echo "        用法: $0 [--install-path=<path>]"
            exit 1
            ;;
    esac
done

if [ -z "${INSTALL_PATH}" ]; then
    if [ -n "${ASCEND_HOME:-}" ]; then
        INSTALL_PATH="${ASCEND_HOME}/opp"
    else
        INSTALL_PATH="/usr/local/Ascend/opp"
    fi
fi

SRC_DIR=$(cd "$(dirname "$0")" && pwd)/vendors
DEST_DIR="${INSTALL_PATH}/opp/vendors/customize"
[ -d "${DEST_DIR}" ] || DEST_DIR="${INSTALL_PATH}/vendors/customize"

echo "[INFO] 安装自定义算子包 ..."
echo "       源路径  : ${SRC_DIR}"
echo "       目标路径: ${DEST_DIR}"
mkdir -p "${DEST_DIR}"
cp -r "${SRC_DIR}/." "${DEST_DIR}/"

echo "[INFO] 安装完成。"
echo "       如需使自定义算子生效，请执行:"
echo "       source ${DEST_DIR%/customize}/bin/set_env.bash"
echo "       或手动将安装路径追加到环境变量 ASCEND_CUSTOM_OPP_PATH。"
RUN_EOF
chmod +x "${RUN_PKG}"

echo ""
echo "=============================================================="
echo " 构建完成！"
echo "   Host tiling 库 : ${TILING_SO}"
echo "   Kernel 目标文件: ${KERNEL_OBJ}"
echo "   算子安装包     : ${RUN_PKG}"
echo " 下一步: 执行 ${RUN_PKG} 部署自定义算子，"
echo "        再运行 scripts/test_atanh.py 或 scripts/run_st_test.sh 进行验证。"
echo "=============================================================="
