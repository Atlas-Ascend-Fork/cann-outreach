#!/bin/bash
# 本地逻辑正确性检查：运行 gcd123 核心算法（broadcast 索引 / 多核切分 / GCD）的 Python 验证用例
# 芯片上板编译验证请在装有 CANN Toolkit 的 Linux 环境执行根目录 build.sh
set -e
cd "$(dirname "$0")/.."
python3 test_gcd123_logic.py
