#!/bin/bash
# =============================================================================
# pack_run.sh —— 把安装目录树打成自解压 .run 安装包
#
# 用法：
#   bash pack_run.sh <package_root> <out_dir> [run_name]
#     package_root : 含 packages/ 的安装根目录（即 build_out/out）
#     out_dir      : .run 输出目录
#     run_name     : 包名，默认 custom_opp_relu
#
# 生成的 .run 执行时会把 packages/ 解压到 ${ASCEND_OPP_PATH}（默认 CANN 的 opp 目录），
# 还原出 vendors/<vendor_name>/ 目录树。
# =============================================================================
set -e

PACKAGE_ROOT=${1:?用法: pack_run.sh <package_root> <out_dir> [run_name]}
OUT_DIR=${2:-.}
RUN_NAME=${3:-custom_opp_relu}

if [ ! -d "${PACKAGE_ROOT}/packages" ]; then
    echo "[ERROR] 未找到 ${PACKAGE_ROOT}/packages，请先执行 cmake --install"
    exit 1
fi

VERSION=$(sed -n 's/^version=//p' "${PACKAGE_ROOT}/packages/vendors/customize/version.info" 2>/dev/null | head -n 1)
VERSION=${VERSION:-1.0.0}
SOC=$(sed -n 's/^compute_unit=//p' "${PACKAGE_ROOT}/packages/vendors/customize/version.info" 2>/dev/null | head -n 1)
SOC=${SOC:-ascend910b}

TMP_DIR=$(mktemp -d)
trap 'rm -rf "${TMP_DIR}"' EXIT

tar -czf "${TMP_DIR}/payload.tar.gz" -C "${PACKAGE_ROOT}" packages

mkdir -p "${OUT_DIR}"
RUN_FILE="${OUT_DIR}/${RUN_NAME}.run"

cat > "${RUN_FILE}" <<'HEADER'
#!/bin/bash
# =============================================================================
# 自定义算子安装包（自解压）
# 安装目标：${ASCEND_OPP_PATH:-/usr/local/Ascend/ascend-toolkit/latest/opp}
# =============================================================================
set -e

TARGET_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/ascend-toolkit/latest/opp}"

if [ ! -d "${TARGET_DIR}" ]; then
    echo "[ERROR] 目标目录不存在：${TARGET_DIR}"
    echo "        请确认 CANN 已安装，或手动指定：export ASCEND_OPP_PATH=/path/to/opp"
    exit 1
fi

ARCHIVE_LINE=$(awk '/^__ARCHIVE_BELOW__$/ {print NR + 1; exit 0}' "$0")
tail -n +"${ARCHIVE_LINE}" "$0" | tar xz -C "${TARGET_DIR}"

echo "[Relu] 安装完成：${TARGET_DIR}/vendors/customize"
exit 0
__ARCHIVE_BELOW__
HEADER

cat "${TMP_DIR}/payload.tar.gz" >> "${RUN_FILE}"
chmod +x "${RUN_FILE}"

echo "[Relu] 已生成安装包：${RUN_FILE} (version=${VERSION}, soc=${SOC})"
