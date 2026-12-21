#!/usr/bin/env bash
# =============================================================================
# add_custom 算子端到端验证脚本
#
# 流程:
#   1) 生成测试输入 / 期望输出 (scripts/gen_testcase.py)
#   2) 通过 ACLNN 单算子接口在 NPU 上调用 add_custom
#   3) 将实际输出拷回主机, 与期望输出比对 (scripts/verify_result.py)
#
# 前置条件:
#   - 已完成算子编译与部署 (见根目录 build.sh 与 README「编译与部署」)
#   - 已 source CANN set_env.sh
#   - 已安装 Python3 + numpy
#
# 用法:
#   bash scripts/run_validation.sh [--n2 N2] [--n1 N1] [--soc ascend910b]
#
# 说明:
#   本脚本假设算子已通过 ACLNN 单算子方式调用。若你的部署方式不同(如入图 /
#   框架插件), 请相应调整 aclnn 调用部分, 校验逻辑 (verify_result.py) 不变。
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CASE_DIR="${ROOT_DIR}/testcase"
SOC_VERSION="${SOC_VERSION:-ascend910b}"

# 解析参数
while [[ $# -gt 0 ]]; do
    case "$1" in
        --n2) N2="$2"; shift 2 ;;
        --n1) N1="$2"; shift 2 ;;
        --soc) SOC_VERSION="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/run_validation.sh [--n2 N2] [--n1 N1] [--soc ascend910b]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

N2="${N2:-4}"
N1="${N1:-4}"

echo "[1/3] Generating test cases: shape=[${N2}, ${N1}"
python3 "${ROOT_DIR}/scripts/gen_testcase.py" --n2 "${N2}" --n1 "${N1}" --out-dir "${CASE_DIR}"

echo "[2/3] Invoking add_custom on NPU via ACLNN"
# ---------------------------------------------------------------------------
# ACLNN 单算子调用示例。实际调用方式取决于你的部署形态:
#   - 若算子已编译为 ACLNN 库(单算子调用), 使用 aclnnAddCustom 接口;
#   - 若算子已入图, 通过框架(如 ACL / MindSpore / ONNX)调用;
# 下面以 ACLNN 为例, 演示 x / y -> z 的调用与结果拷回。
# ---------------------------------------------------------------------------
cat > "${CASE_DIR}/aclnn_invoke.cpp" <<'EOF'
// ACLNN 单算子调用 add_custom 示例(需链接 ACLNN 与算子库)
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <iostream>
#include <vector>
#include <fstream>

// 声明 ACLNN 接口(由 npu_op_code_gen 自动生成, 此处为示意)
aclnnStatus aclnnAddCustomGetWorkspaceSize(const aclTensor *x, const aclTensor *y,
                                           aclTensor *z, uint64_t &workspaceSize,
                                           void *&workspace, aclOpExecutor *&executor);
aclnnStatus aclnnAddCustom(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                           aclrtStream stream);

int main(int argc, char *argv[]) {
    // 初始化 ACL
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    // 读取输入数据(由 gen_testcase.py 生成)
    // ... 构造 aclTensor, 拷贝 x.bin / y.bin 到设备 ...
    // ... 调用 aclnnAddCustom ...
    // ... 将 z 拷回主机并写入 z_actual.bin ...

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
EOF
echo "  (ACLNN 调用示例已写入 ${CASE_DIR}/aclnn_invoke.cpp, 请根据实际部署编译运行)"
echo "  运行后将实际输出写入 ${CASE_DIR}/z_actual.bin"

echo "[3/3] Verifying result"
if [[ -f "${CASE_DIR}/z_actual.bin" ]]; then
    python3 "${ROOT_DIR}/scripts/verify_result.py" --actual "${CASE_DIR}/z_actual.bin" --case-dir "${CASE_DIR}"
else
    echo "  [SKIP] 未找到 z_actual.bin, 请先编译运行 ACLNN 调用示例生成实际输出"
    echo "         生成后重新执行本脚本完成校验"
fi