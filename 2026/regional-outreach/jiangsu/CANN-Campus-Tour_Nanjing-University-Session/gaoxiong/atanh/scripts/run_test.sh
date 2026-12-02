#!/bin/sh
# run_test.sh - atanh 工程本地验证入口（无设备环境可用）
#
# 流程：静态结构自检 -> 编译(build.sh) -> 校验工具自检 -> 生成 golden 数据
#       -> 打印设备侧验证步骤（仅打印，不执行）
# 任一环节失败立即退出，错误码透传。
#
# 用法：bash scripts/run_test.sh [--skip-build]

set -e

case "$0" in
    */*)  SCRIPT_DIR=${0%/*} ;;
    *\\*) SCRIPT_DIR=${0%\\*} ;;
    *)    SCRIPT_DIR=. ;;
esac
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
if [ -z "$ROOT" ]; then
    printf '[FAIL] 无法解析工程根目录\n' >&2
    exit 1
fi
DATA_DIR="$ROOT/build/data"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build)
            SKIP_BUILD=1
            ;;
        -h|--help)
            printf '用法: %s [--skip-build]\n' "$0"
            printf '  --skip-build  跳过 build.sh 编译步骤\n'
            exit 0
            ;;
        *)
            printf '[FAIL] 未知参数: %s\n' "$arg" >&2
            printf '用法: %s [--skip-build]\n' "$0" >&2
            exit 2
            ;;
    esac
done

printf '工程根目录: %s\n' "$ROOT"

printf '\n== [1/4] 静态结构自检: scripts/verify_project.sh ==\n'
if [ ! -f "$SCRIPT_DIR/verify_project.sh" ]; then
    printf '[FAIL] 未找到 %s\n' "$SCRIPT_DIR/verify_project.sh" >&2
    exit 1
fi
sh "$SCRIPT_DIR/verify_project.sh"

printf '\n== [2/4] 编译算子: build.sh ==\n'
if [ "$SKIP_BUILD" -eq 1 ]; then
    printf '[SKIP] 已指定 --skip-build，跳过编译\n'
else
    if [ ! -f "$ROOT/build.sh" ]; then
        printf '[FAIL] 未找到编译入口: %s\n' "$ROOT/build.sh" >&2
        exit 1
    fi
    ( cd "$ROOT" && sh ./build.sh )
    printf '[PASS] build.sh 执行完成\n'
fi

printf '\n== [3/4] 离线精度校验工具自检: test_atanh.py --self-check ==\n'
PYTHON=
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys' >/dev/null 2>&1; then
        PYTHON=$candidate
        break
    fi
done
if [ -z "$PYTHON" ]; then
    printf '[FAIL] 未找到可用的 python3/python（候选解释器需能执行 import sys）\n' >&2
    exit 1
fi
PYTHON_VERSION=$("$PYTHON" --version 2>&1)
printf '[INFO] 使用解释器: %s (%s)\n' "$PYTHON" "$PYTHON_VERSION"
"$PYTHON" "$SCRIPT_DIR/test_atanh.py" --self-check

printf '\n== [4/4] 生成 golden 数据: %s ==\n' "$DATA_DIR"
mkdir -p "$DATA_DIR"
"$PYTHON" "$SCRIPT_DIR/test_atanh.py" --gen-data "$DATA_DIR"

printf '\n== 设备侧验证步骤（仅打印，不执行）==\n'
cat <<'EOF'
# 以下步骤需要在装有 CANN 的昇腾 NPU 环境上人工执行，本脚本不执行它们。
#
# 1) 编译并安装自定义算子包（设备侧环境）：
#      cd <工程根目录> && ./build.sh
#    产物位于 build/ 与 output/，按 CANN 自定义算子工程的 run 包方式安装。
#
# 2) 准备输入与 golden（本脚本已在 build/data 下生成）：
#      build/data/input_x.bin   输入 x，float16，ND，形状 [N4, N3, N2, N1]
#      build/data/golden_y.bin  golden y，float16，同形状
#
# 3) 用 msopst 运行单算子用例，把算子输出保存为 output_y.bin：
#      msopst create -i atanh_case.json -out ./msopst_out
#      msopst run -i ./msopst_out/atanh_case.json -soc ascend910b -out ./msopst_out
#    （参数以本机 msopst --help 为准；算子名 Atanh，输入 x、输出 y，单输入单输出）
#
# 4) 如果你用 ACLRT/直调方式跑自定义算子，同样把输出按 float16 连续内存落盘为
#    output_y.bin（元素顺序与输入一致，无 padding）。
#
# 5) 与 golden 对比（可在设备侧或回传到无设备环境执行）：
#      python3 scripts/test_atanh.py --compare build/data/golden_y.bin output_y.bin
#    容差 rtol=1e-3、atol=1e-3；超差时退出码非 0。
#
# 6) 关注点：kernel 入口为 atanh(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)，
#    tiling 结构字段 totalLength/tileLength/tileNum/tilesPerCore 需与 host 侧一致，
#    fp16 输入在 UB 上升 fp32 后再调 Atanh，尾块按 curLength 处理。
#
# 注意：build/ 与 output/ 是运行期产物，重新执行 scripts/verify_project.sh 前请先清理。
EOF

printf '\n[PASS] 本地流程完成：结构自检 / 编译 / 工具自检 / golden 生成\n'
