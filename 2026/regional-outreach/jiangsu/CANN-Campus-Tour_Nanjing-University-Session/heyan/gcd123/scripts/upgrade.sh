#!/bin/bash
#
# gcd123 算子包升级脚本：卸载旧版本后安装新版本
#
# 用法:
#   bash scripts/upgrade.sh          # 交互式确认后升级
#   bash scripts/upgrade.sh -y       # 跳过确认
#
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ASSUME_YES=0
[[ "${1:-}" == "-y" || "${1:-}" == "--yes" ]] && ASSUME_YES=1

if [[ -z "${ASCEND_OPP_PATH:-}" && -z "${ASCEND_TOOLKIT_INSTALL_DIR:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    for p in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit; do
        if [[ -f "${p}/set_env.sh" ]]; then
            # shellcheck disable=SC1091
            source "${p}/set_env.sh"
            break
        fi
    done
fi

RUN_PKG="$(find "${ROOT_DIR}/build" -name 'custom_opp_*.run' -print 2>/dev/null | sort | tail -1)"
if [[ -z "${RUN_PKG}" ]]; then
    echo "错误: 未找到编译产物 custom_opp_*.run，请先执行 ./build.sh" >&2
    exit 1
fi

VENDOR_DIR="${ASCEND_OPP_PATH:-/usr/local/Ascend/cann/opp}/vendors/customize"
if [[ -d "${VENDOR_DIR}" ]]; then
    echo "检测到旧版本: ${VENDOR_DIR}"
    if [[ ${ASSUME_YES} -eq 0 ]]; then
        read -r -p "将删除该目录并安装新版本，是否继续？[y/N] " ans
        [[ "${ans:-N}" == "y" || "${ans:-N}" == "Y" ]] || { echo "已取消"; exit 0; }
    fi
    # 优先使用旧包自带的卸载脚本，否则直接移除
    if [[ -x "${VENDOR_DIR}/scripts/uninstall.sh" ]]; then
        bash "${VENDOR_DIR}/scripts/uninstall.sh"
    else
        rm -rf "${VENDOR_DIR}"
    fi
fi

echo "安装新版本: ${RUN_PKG}"
bash "${RUN_PKG}"
echo "升级完成。"
