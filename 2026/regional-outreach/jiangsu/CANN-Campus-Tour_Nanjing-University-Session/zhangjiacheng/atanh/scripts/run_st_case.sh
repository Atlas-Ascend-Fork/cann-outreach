#!/bin/bash
# run_st_case.sh —— atanh 算子系统测试（ST）运行脚本
#
# 在已部署 atanh 算子包的环境中，运行 ST 测试用例验证算子功能。
#
# 用法:
#   ./run_st_case.sh [test_case_dir]
#
# 说明:
#   - 若未指定 test_case_dir，默认使用当前目录下的 st_cases/（需自行准备）
#   - 实际测试框架（如 st、pytest）以项目实际配置为准，此处为通用示例

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 默认测试用例目录（可通过参数覆盖）
TEST_DIR="${1:-${SCRIPT_DIR}/st_cases}"

if [[ ! -d "${TEST_DIR}" ]]; then
    echo "错误: 测试用例目录不存在: ${TEST_DIR}" >&2
    echo "请准备 ST 测试用例或指定正确的目录路径。" >&2
    exit 1
fi

echo "==> 运行 atanh ST 测试用例: ${TEST_DIR}"

# 示例：使用 Python pytest 运行（根据实际框架调整）
if command -v pytest &> /dev/null; then
    pytest "${TEST_DIR}" -v
elif command -v python3 &> /dev/null; then
    # 回退：逐个运行 Python 测试脚本
    for test_script in "${TEST_DIR}"/test_*.py; do
        if [[ -f "${test_script}" ]]; then
            echo "运行: ${test_script}"
            python3 "${test_script}"
        fi
    done
else
    echo "错误: 未找到 pytest 或 python3，无法运行测试。" >&2
    exit 1
fi

echo "ST 测试完成。"
