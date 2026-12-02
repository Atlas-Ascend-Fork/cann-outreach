#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_data.py — add_custom 验证数据生成（辅助脚本）

生成确定性伪随机 float16 输入 x、y 与 golden 结果 z = x + y，
以 little-endian float16 裸数据（.bin）落盘，可被
test_aclnn_add_custom（C++ aclnn 测试）与 verify_result.py 直接读取。

LCG 参数与 test_aclnn_add_custom.cpp 的自生成逻辑一致，同 seed 产出相同数据。

用法：
    python3 gen_data.py [-o DATA_DIR] [--n2 8] [--n1 2048]
                        [--seed-x 0xA11CE] [--seed-y 0xB22CE]
输出（写入 DATA_DIR）：
    x.bin        输入 x（小端 float16 裸数据）
    y.bin        输入 y（小端 float16 裸数据）
    golden_z.bin golden = x + y（float 求和后舍入到 float16）
    meta.json    shape / dtype / format / seed 元信息
"""

import argparse
import json
import os

import numpy as np

LCG_MUL = 1664525
LCG_ADD = 1013904223
MOD = 1 << 32


def lcg_floats(count: int, seed: int) -> np.ndarray:
    """确定性伪随机 float32 数组，取值 [0.01, 1.0)（与 C++ 测试自生成一致）"""
    out = np.empty(count, dtype=np.float32)
    state = seed % MOD
    for i in range(count):
        state = (state * LCG_MUL + LCG_ADD) % MOD
        r = ((state >> 8) & 0xFFFFFF) / 16777215.0
        out[i] = 0.01 + r * 0.99
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 add_custom 验证数据")
    parser.add_argument("-o", "--output-dir", default="data", help="输出目录（默认 data）")
    parser.add_argument("--n2", type=int, default=8, help="行数 N2（默认 8）")
    parser.add_argument("--n1", type=int, default=2048, help="列数 N1（默认 2048）")
    parser.add_argument("--seed-x", type=lambda s: int(s, 0), default=0xA11CE,
                        help="x 随机种子（默认 0xA11CE）")
    parser.add_argument("--seed-y", type=lambda s: int(s, 0), default=0xB22CE,
                        help="y 随机种子（默认 0xB22CE）")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    total = args.n2 * args.n1

    x = lcg_floats(total, args.seed_x).astype(np.float16)
    y = lcg_floats(total, args.seed_y).astype(np.float16)
    golden = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)

    x_path = os.path.join(args.output_dir, "x.bin")
    y_path = os.path.join(args.output_dir, "y.bin")
    z_path = os.path.join(args.output_dir, "golden_z.bin")
    x.tofile(x_path)
    y.tofile(y_path)
    golden.tofile(z_path)

    meta = {
        "op": "add_custom",
        "shape": [args.n2, args.n1],
        "dtype": "float16",
        "format": "ND",
        "seed_x": args.seed_x,
        "seed_y": args.seed_y,
    }
    with open(os.path.join(args.output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[gen_data] wrote {x_path} ({total} x float16)")
    print(f"[gen_data] wrote {y_path} ({total} x float16)")
    print(f"[gen_data] wrote {z_path} (golden = x + y)")
    print(f"[gen_data] shape={meta['shape']} dtype={meta['dtype']} format={meta['format']}")


if __name__ == "__main__":
    main()
