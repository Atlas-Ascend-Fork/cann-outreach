#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 gcd123（Gcd，最大公约数）算子的验证数据。

每个用例在输出目录下生成一个 case_xx_xxx/ 子目录，包含：
    self.bin        float16 输入 1（self）
    other.bin       float16 输入 2（other）
    golden.bin      float16 期望输出（NumPy 按与 Kernel 完全一致的语义计算）
    singleop.json   atc 单算子模型描述，可用于编译单算子 .om 后上板执行
    case_info.json  用例元信息，供 compare_result.py / verify.sh 读取

同时在输出目录根下生成 manifest.json 汇总全部用例。

数值约定（与 Kernel 实现一致）：
    1. 输入按 float16 存储，元素为整数，取值范围 |x| <= 2048
       （float16 只能精确表示该范围内的整数，超出后取整会丢精度）
    2. 负数取绝对值参与计算
    3. gcd(a, 0) = a，gcd(0, 0) = 0

用法：
    python3 scripts/gen_test_data.py
    python3 scripts/gen_test_data.py --output-dir /tmp/gcd123_data --seed 7
    python3 scripts/gen_test_data.py --clean
"""

import argparse
import json
import os
import shutil
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("[ERROR] 需要 numpy：pip install numpy")

DTYPE = "float16"
OP_TYPE = "Gcd123"
# float16 可精确表示的整数上限
FLOAT16_EXACT_INT_LIMIT = 2048

# 用例集：覆盖同 Shape、各种 4 维广播组合、标量广播与含 0 的边界场景
CASES = [
    dict(name="case_01_same_shape", self_shape=(2, 3, 4, 5), other_shape=(2, 3, 4, 5),
         value_high=64, zero_ratio=0.0),
    dict(name="case_02_bcast_last_dim", self_shape=(2, 3, 4, 5), other_shape=(2, 3, 4, 1),
         value_high=64, zero_ratio=0.0),
    dict(name="case_03_bcast_tail_two_dim", self_shape=(2, 3, 4, 5), other_shape=(2, 1, 4, 1),
         value_high=128, zero_ratio=0.0),
    dict(name="case_04_bcast_self", self_shape=(1, 3, 1, 5), other_shape=(2, 3, 4, 5),
         value_high=256, zero_ratio=0.0),
    dict(name="case_05_scalar_broadcast", self_shape=(1, 1, 1, 1), other_shape=(2, 3, 4, 5),
         value_high=64, zero_ratio=0.0),
    dict(name="case_06_bcast_mixed", self_shape=(2, 1, 1, 5), other_shape=(1, 3, 4, 1),
         value_high=512, zero_ratio=0.0),
    dict(name="case_07_with_zeros", self_shape=(3, 1, 2, 8), other_shape=(1, 4, 1, 8),
         value_high=1024, zero_ratio=0.3),
    dict(name="case_08_float16_limit", self_shape=(1, 2, 3, 4), other_shape=(2, 1, 3, 4),
         value_high=FLOAT16_EXACT_INT_LIMIT, zero_ratio=0.0),
]


def make_int_input(rng, shape, value_high, zero_ratio):
    """生成非负整数输入（保证能被 float16 精确表示）。"""
    data = rng.integers(1, value_high + 1, size=shape, dtype=np.int64)
    if zero_ratio > 0.0:
        zero_mask = rng.random(shape) < zero_ratio
        if not zero_mask.any():
            zero_mask.flat[0] = True
        data = np.where(zero_mask, 0, data)
    return data


def compute_golden(self_int, other_int):
    """按 Kernel 的语义计算期望输出：广播后逐元素求 gcd，结果转回 float16。"""
    lhs = np.abs(self_int).astype(np.int64)
    rhs = np.abs(other_int).astype(np.int64)
    lhs, rhs = np.broadcast_arrays(lhs, rhs)
    return np.gcd(lhs, rhs).astype(np.float16)


def self_check(lhs, rhs, golden):
    """自检：golden 必须同时整除两个输入，且 gcd(0, 0) = 0。"""
    gcd_val = golden.astype(np.int64)
    lhs_b, rhs_b = np.broadcast_arrays(lhs.astype(np.int64), rhs.astype(np.int64))
    both_zero = (lhs_b == 0) & (rhs_b == 0)
    if np.any(both_zero & (gcd_val != 0)):
        return False, "存在 gcd(0, 0) != 0 的元素"
    nonzero_gcd = gcd_val > 0
    if np.any(nonzero_gcd & (gcd_val > np.minimum(np.where(lhs_b == 0, gcd_val, lhs_b),
                                                  np.where(rhs_b == 0, gcd_val, rhs_b)))):
        return False, "golden 大于两个输入中的较小非零值"
    for arr, name in ((lhs_b, "self"), (rhs_b, "other")):
        need_div = nonzero_gcd & (arr != 0)
        if np.any(need_div & (np.mod(arr, np.where(nonzero_gcd, gcd_val, 1)) != 0)):
            return False, "%s 存在不能被 golden 整除的元素" % name
    return True, "通过"


def write_bin(path, array):
    """按 float16 小端连续存储写 bin 文件。"""
    np.ascontiguousarray(array, dtype=np.float16).tofile(path)


def build_singleop_desc(self_shape, other_shape, out_shape):
    """构造 atc --singleop 使用的单算子模型描述。"""
    return {
        "op": OP_TYPE,
        "input_desc": [
            {"format": "ND", "shape": list(self_shape), "type": DTYPE},
            {"format": "ND", "shape": list(other_shape), "type": DTYPE},
        ],
        "output_desc": [
            {"format": "ND", "shape": list(out_shape), "type": DTYPE},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="生成 gcd123 算子的验证数据")
    parser.add_argument("--output-dir", default=None,
                        help="输出目录，默认 <工程根>/build_out/test_data")
    parser.add_argument("--seed", type=int, default=2024, help="随机种子，默认 2024")
    parser.add_argument("--soc-version", default="Ascend910B1",
                        help="打印 atc 命令时使用的 SoC 版本，默认 Ascend910B1")
    parser.add_argument("--clean", action="store_true", help="生成前先清空输出目录")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    output_dir = args.output_dir or os.path.join(project_dir, "build_out", "test_data")

    if args.clean and os.path.isdir(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    manifest = {"op": OP_TYPE, "dtype": DTYPE, "seed": args.seed, "cases": []}

    print("=" * 96)
    print("生成 gcd123 验证数据 -> %s" % output_dir)
    print("=" * 96)
    print("%-26s %-16s %-16s %-16s %10s" %
          ("用例", "self Shape", "other Shape", "out Shape", "元素数"))

    all_ok = True
    for case in CASES:
        self_int = make_int_input(rng, case["self_shape"], case["value_high"], case["zero_ratio"])
        other_int = make_int_input(rng, case["other_shape"], case["value_high"], case["zero_ratio"])
        self_np = self_int.astype(np.float16)
        other_np = other_int.astype(np.float16)
        out_shape = tuple(np.broadcast_shapes(case["self_shape"], case["other_shape"]))
        golden = compute_golden(self_int, other_int)

        ok, message = self_check(self_int, other_int, golden)
        all_ok = all_ok and ok

        case_dir = os.path.join(output_dir, case["name"])
        os.makedirs(case_dir, exist_ok=True)
        write_bin(os.path.join(case_dir, "self.bin"), self_np)
        write_bin(os.path.join(case_dir, "other.bin"), other_np)
        write_bin(os.path.join(case_dir, "golden.bin"), golden)

        case_info = {
            "name": case["name"],
            "self_shape": list(case["self_shape"]),
            "other_shape": list(case["other_shape"]),
            "out_shape": list(out_shape),
            "dtype": DTYPE,
            "files": {
                "self": "self.bin",
                "other": "other.bin",
                "golden": "golden.bin",
                "singleop": "singleop.json",
            },
            "self_check": message,
        }
        with open(os.path.join(case_dir, "case_info.json"), "w", encoding="utf-8") as fp:
            json.dump(case_info, fp, ensure_ascii=False, indent=2)
        with open(os.path.join(case_dir, "singleop.json"), "w", encoding="utf-8") as fp:
            json.dump(build_singleop_desc(case["self_shape"], case["other_shape"], out_shape),
                      fp, ensure_ascii=False, indent=2)

        manifest["cases"].append(os.path.join(case["name"], "case_info.json"))
        print("%-26s %-16s %-16s %-16s %10d %s" %
              (case["name"], str(case["self_shape"]), str(case["other_shape"]),
               str(out_shape), golden.size, "OK" if ok else "失败: " + message))

    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)

    print("-" * 96)
    print("数值约定：输入为 |x| <= %d 的整数，负数取绝对值；gcd(0, 0) = 0"
          % FLOAT16_EXACT_INT_LIMIT)
    print("上板执行示例（单算子模型）：")
    print("  atc --singleop=%s/case_01_same_shape/singleop.json \\" % output_dir)
    print("      --output=%s/case_01_same_shape/model --soc_version=%s"
          % (output_dir, args.soc_version))
    print("再用 ACL 程序或 msame 以 self.bin / other.bin 作为输入执行，"
          "把输出写成 out.bin 后：")
    print("  ./scripts/verify.sh --actual-dir %s" % output_dir)
    print("=" * 96)

    if not all_ok:
        sys.exit("[ERROR] 部分用例的 golden 自检未通过，请检查生成逻辑")
    return 0


if __name__ == "__main__":
    sys.exit(main())
