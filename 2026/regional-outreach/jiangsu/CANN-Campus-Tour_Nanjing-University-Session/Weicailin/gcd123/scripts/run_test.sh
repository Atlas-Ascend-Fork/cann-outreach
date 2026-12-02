#!/bin/bash
# Gcd123 一键辅助脚本：CPU 单元测试 + 测试数据生成。
#
# 用法:
#   bash scripts/run_test.sh
#
# NPU 验证（需在装有 CANN 的 Atlas 环境）:
#   1) bash build.sh <soc_version>            # 编译算子
#   2) ./build_out/custom_opp_*.run           # 安装算子包
#   3) 在 NPU 上运行算子，将每个 case 的输出保存为 scripts/data/<case>/out.bin
#   4) python3 scripts/verify_result.py --data-dir scripts/data
set -e
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(dirname "${script_dir}")"
data_dir="${script_dir}/data"

echo "=================================================="
echo "== [1/2] CPU 单元测试（无需 NPU）"
echo "=================================================="
python3 "${script_dir}/test_gcd123.py"

echo ""
echo "=================================================="
echo "== [2/2] 生成测试数据与 golden 参考"
echo "=================================================="
python3 "${script_dir}/gen_data.py" --out-dir "${data_dir}"

echo ""
echo "完成。后续在 NPU 环境中按以下步骤做端到端验证："
echo "  1) bash ${root_dir}/build.sh <soc_version>        # 编译算子"
echo "  2) 安装并运行算子，将各 case 输出存为 ${data_dir}/<case>/out.bin"
echo "  3) python3 ${script_dir}/verify_result.py --data-dir ${data_dir}"
