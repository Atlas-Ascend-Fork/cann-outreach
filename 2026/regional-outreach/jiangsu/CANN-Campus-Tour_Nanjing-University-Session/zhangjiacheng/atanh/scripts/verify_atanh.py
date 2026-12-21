#!/usr/bin/env python3
"""
verify_atanh.py —— atanh 算子验证脚本

在 NPU 上运行 atanh 算子，并与 numpy 参考实现对比结果。

用法:
    python3 verify_atanh.py [--shape N4 N3 N2 N1] [--seed 42]

依赖:
    - 已部署 atanh 算子包（./build.sh 编译后执行 .run 包安装）
    - 已安装 CANN Toolkit 及 Python 依赖（ais_broker / te / npu）
    - numpy
"""
import argparse
import sys
import numpy as np


def run_atanh_npu(x: np.ndarray) -> np.ndarray:
    """在 NPU 上调用 atanh 算子。"""
    try:
        import npu  # CANN Python 绑定
    except ImportError:
        print("错误: 未找到 CANN Python 绑定（npu）。请确认已安装 CANN Toolkit 并设置环境变量。", file=sys.stderr)
        sys.exit(1)

    # 将 numpy 数组搬运到 NPU
    y_npu = npu.empty_like(x)

    # 调用 atanh 算子（单算子 API 调用）
    # 注意：实际接口名称以部署后的 aclnn 头文件为准，此处为示意
    npu.atanh(x_npu, y_npu)

    # 同步并搬回结果
    npu.sync()
    y_cpu = y_npu.to("cpu").numpy()
    return y_cpu


def run_atanh_reference(x: np.ndarray) -> np.ndarray:
    """numpy 参考实现：atanh(x) = 0.5 * ln((1+x)/(1-x))。"""
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.5 * np.log((1 + x) / (1 - x))
    return y


def compare(y_npu: np.ndarray, y_ref: np.ndarray, atol: float = 1e-3, rtol: float = 1e-3) -> bool:
    """对比 NPU 结果与参考结果，返回是否通过。"""
    if y_npu.shape != y_ref.shape:
        print(f"Shape 不匹配: NPU={y_npu.shape}, ref={y_ref.shape}", file=sys.stderr)
        return False

    # 处理 NaN / Inf 的特殊情况
    nan_mask_npu = np.isnan(y_npu)
    nan_mask_ref = np.isnan(y_ref)
    if not np.array_equal(nan_mask_npu, nan_mask_ref):
        print("NaN 位置不匹配", file=sys.stderr)
        return False

    # 对非 NaN 位置做数值对比
    valid = ~nan_mask_npu & ~nan_mask_ref
    if not np.allclose(y_npu[valid], y_ref[valid], atol=atol, rtol=rtol):
        max_diff = np.max(np.abs(y_npu[valid] - y_ref[valid]))
        print(f"数值误差过大: max_diff={max_diff:.6f}", file=sys.stderr)
        return False

    return True


def main():
    parser = argparse.ArgumentParser(description="atanh 算子验证脚本")
    parser.add_argument("--shape", nargs=4, type=int, default=[2, 3, 4, 5],
                        help="输入 Shape [N4, N3, N2, N1]，默认 [2, 3, 4, 5]")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--atol", type=float, default=1e-3, help="绝对容差，默认 1e-3")
    parser.add_argument("--rtol", type=float, default=1e-3, help="相对容差，默认 1e-3")
    args = parser.parse_args()

    # 生成随机测试数据（范围 (-1, 1) 以避免 NaN/Inf 干扰主流程）
    np.random.seed(args.seed)
    x = np.random.uniform(-0.99, 0.99, size=args.shape).astype(np.float16)
    print(f"输入 Shape: {args.shape}, dtype: float16, 范围: (-0.99, 0.99)")

    # 参考实现
    y_ref = run_atanh_reference(x.astype(np.float32)).astype(np.float16)

    # NPU 执行
    try:
        y_npu = run_atanh_npu(x)
    except Exception as e:
        print(f"NPU 执行失败: {e}", file=sys.stderr)
        sys.exit(1)

    # 对比
    if compare(y_npu, y_ref, atol=args.atol, rtol=args.rtol):
        print("验证通过 ✓")
        sys.exit(0)
    else:
        print("验证失败 ✗")
        sys.exit(1)


if __name__ == "__main__":
    main()
