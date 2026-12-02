#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify.py — add_custom 算子辅助验证脚本

提供三类验证（可单独或组合执行）：

  1) 部署检查（无需 NPU）：
       python3 scripts/verify.py --check-deploy
     检查算子包是否已正确部署到 $ASCEND_OPP_PATH/vendors/customize/ 下。

  2) CPU 参考（无需 NPU，需要 numpy）：
       python3 scripts/verify.py --cpu-ref
     生成 shape [8, 2048] 的 2 维 float16 测试张量，计算 CPU 参考结果 z = x + y
     并保存为 .npy 文件，可用于与设备侧结果离线比对。

  3) 端到端验证（需要 CANN 环境 + NPU）：
       python3 scripts/verify.py --run
     调用 scripts/run_test.sh 编译并运行 ACL 单算子接口测试，
     根据退出码与 "test pass" 输出判定通过与否。

示例（完整验证）：
       python3 scripts/verify.py --check-deploy --cpu-ref --run
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile


def get_cann_dir():
    return os.environ.get("ASCEND_HOME_PATH") or os.environ.get("CANN_PACKAGE_DIR")


def check_deploy():
    """检查算子包是否已部署到 CANN opp 目录。"""
    print("=" * 60)
    print("[1/3] 检查算子部署状态 ...")
    cann = get_cann_dir()
    if not cann:
        print("  [WARN] 未检测到 CANN 环境变量（ASCEND_HOME_PATH / CANN_PACKAGE_DIR），无法检查部署。")
        print("         请先执行: source /usr/local/Ascend/cann/set_env.sh")
        return False
    opp_path = os.environ.get("ASCEND_OPP_PATH") or os.path.join(cann, "opp", "vendors", "customize")
    expected = [
        os.path.join(opp_path, "op_api", "include", "aclnn_add_custom.h"),
        os.path.join(opp_path, "op_api", "lib"),
        os.path.join(opp_path, "op_impl"),
    ]
    ok = True
    for path in expected:
        exists = os.path.exists(path)
        print("  [OK]   {}".format(path) if exists else "  [MISS] {}".format(path))
        ok = ok and exists
    if ok:
        print("  部署检查 PASSED")
    else:
        print("  部署检查 FAILED：请先在工程根目录执行 ./build.sh 完成编译与部署。")
    return ok


def cpu_ref():
    """使用 numpy 生成 CPU 参考结果 z = x + y（float16，2 维 ND）。"""
    print("=" * 60)
    print("[2/3] 生成 CPU 参考（numpy, float16, [8, 2048]）...")
    try:
        import numpy as np
    except ImportError:
        print("  [SKIP] 未安装 numpy，跳过 CPU 参考生成（可执行: pip install numpy）。")
        return True

    shape = (8, 2048)  # 总元素数 16384，与 Tiling 约束一致
    n = shape[0] * shape[1]
    i = np.arange(n, dtype=np.int64)
    x = ((i * 3) % 100 - 50).astype(np.float16).reshape(shape)
    y = ((i * 7) % 100 - 50).astype(np.float16).reshape(shape)
    z_ref = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    out_dir = tempfile.mkdtemp(prefix="add_custom_verify_")
    print("  shape = {}, dtype = float16, format = ND（行优先）".format(shape))
    print("  x 取值范围 = [{}, {}], y 取值范围 = [{}, {}]".format(
        int(x.min()), int(x.max()), int(y.min()), int(y.max())))
    for name, arr in (("x", x), ("y", y), ("z_ref", z_ref)):
        path = os.path.join(out_dir, "{}_{}x{}.npy".format(name, shape[0], shape[1]))
        np.save(path, arr)
        print("  {}: {}".format(name, path))
    print("  CPU 参考生成 PASSED（可保存的输入/参考文件路径见上，用于离线比对）")
    return True


def run_e2e():
    """编译并运行 C++ 端到端测试（内部调用 run_test.sh）。"""
    print("=" * 60)
    print("[3/3] 运行端到端验证（ACL 单算子接口）...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_sh = os.path.join(script_dir, "run_test.sh")
    if not os.path.isfile(run_sh):
        print("  [FAIL] 未找到 {}".format(run_sh))
        return False
    if shutil.which("bash") is not None:
        proc = subprocess.run(["bash", run_sh], capture_output=True, text=True)
    else:
        proc = subprocess.run([run_sh], capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    passed = proc.returncode == 0 and "test pass" in (proc.stdout or "")
    print("  端到端验证 {}".format("PASSED" if passed else "FAILED"))
    return passed


def main():
    parser = argparse.ArgumentParser(description="add_custom 算子辅助验证脚本")
    parser.add_argument("--check-deploy", action="store_true",
                        help="检查算子是否已部署到 CANN opp 目录")
    parser.add_argument("--cpu-ref", action="store_true",
                        help="生成 CPU 参考结果（需要 numpy，无需 NPU）")
    parser.add_argument("--run", action="store_true",
                        help="编译并运行 C++ 端到端测试（需要 CANN 环境与 NPU）")
    args = parser.parse_args()

    if not (args.check_deploy or args.cpu_ref or args.run):
        args.check_deploy = True
        args.cpu_ref = True
        print("[INFO] 未指定参数，默认执行 --check-deploy 与 --cpu-ref。")

    results = []
    if args.check_deploy:
        results.append(check_deploy())
    if args.cpu_ref:
        results.append(cpu_ref())
    if args.run:
        results.append(run_e2e())

    print("=" * 60)
    if results and all(results):
        print("verify: ALL PASSED")
        return 0
    print("verify: 存在未通过的检查项，请查看上方详情。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
