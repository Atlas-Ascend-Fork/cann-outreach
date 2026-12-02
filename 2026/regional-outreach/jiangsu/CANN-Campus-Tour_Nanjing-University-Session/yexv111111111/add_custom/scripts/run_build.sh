#!/usr/bin/env bash
# add_custom 一键构建脚本
# 用法: bash scripts/run_build.sh [SOC_VERSION]
# 依赖: 已安装 CANN（msopgen / cmake），或由脚本自动 source set_env.sh
set -Eeuo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if [[ $# -ge 1 ]]; then
    SOC_VERSION="$1"
elif [[ -z "${SOC_VERSION:-}" ]]; then
    SOC_VERSION=$(
        python3 -c "import acl; print(acl.get_soc_name())" 2>/dev/null ||
            echo "Ascend910B2"
    )
fi

echo "==> SoC Version: ${SOC_VERSION}"
echo "==> Project dir: ${ROOT_DIR}"

cd "${ROOT_DIR}"
SOC_VERSION="${SOC_VERSION}" bash ./build.sh "$@"
