#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比对 gcd123 算子的设备侧输出与 golden 结果。

比对方式：默认逐元素严格相等（GCD 结果是整数，float16 可精确表示，不引入容差）；
如需容忍微小误差，可用 --atol 放宽。

用法：
    python3 scripts/compare_result.py \
        --case-dir build_out/test_data/case_01_same_shape \
        --actual  build_out/test_data/case_01_same_shape/out.bin

返回值：0 表示全部匹配，1 表示存在不一致或文件异常。
"""

import argparse
import json
import os
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("[ERROR] 需要 numpy：pip install numpy")


def load_case_info(case_dir):
    info_path = os.path.join(case_dir, "case_info.json")
    if not os.path.isfile(info_path):
        raise IOError("未找到用例描述文件: %s" % info_path)
    with open(info_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def load_bin(path, expected_count):
    if not os.path.isfile(path):
        raise IOError("未找到数据文件: %s" % path)
    data = np.fromfile(path, dtype=np.float16)
    if data.size != expected_count:
        raise ValueError("元素个数不符: %s 期望 %d，实际 %d" % (path, expected_count, data.size))
    return data


def main():
    parser = argparse.ArgumentParser(description="比对 gcd123 算子输出与 golden 结果")
    parser.add_argument("--case-dir", required=True, help="用例目录（包含 case_info.json）")
    parser.add_argument("--actual", default="out.bin",
                        help="设备侧输出 bin 路径，默认 <case-dir>/out.bin")
    parser.add_argument("--atol", type=float, default=0.0, help="允许的绝对误差，默认 0")
    parser.add_argument("--max-report", type=int, default=8, help="最多打印多少条不一致元素")
    args = parser.parse_args()

    try:
        case_info = load_case_info(args.case_dir)
        out_shape = tuple(case_info["out_shape"])
        count = int(np.prod(out_shape)) if out_shape else 1
        golden_base = case_info.get("files", {}).get("golden", "golden.bin")
        golden_path = os.path.join(args.case_dir, golden_base)
        actual_path = args.actual
        if not os.path.isabs(actual_path) and not os.path.isfile(actual_path):
            actual_path = os.path.join(args.case_dir, actual_path)

        golden = load_bin(golden_path, count)
        actual = load_bin(actual_path, count)
    except (IOError, ValueError) as err:
        print("[ERROR] %s" % err)
        return 1

    golden_f = golden.astype(np.float32)
    actual_f = actual.astype(np.float32)
    diff = np.abs(golden_f - actual_f)
    mismatch = diff > args.atol
    mismatch_count = int(np.count_nonzero(mismatch))

    name = case_info.get("name", os.path.basename(os.path.normpath(args.case_dir)))
    print("用例   : %s" % name)
    print("out    : %s (shape=%s, 元素数=%d)" % (out_shape, list(out_shape), count))
    print("golden : %s" % os.path.basename(golden_path))
    print("actual : %s" % actual_path)
    if mismatch_count == 0:
        print("结果   : 通过（%d 个元素全部匹配，atol=%g）" % (count, args.atol))
        return 0

    print("结果   : 失败（不一致 %d / %d，占比 %.4f%%，最大绝对误差 %g）"
          % (mismatch_count, count, 100.0 * mismatch_count / max(count, 1),
             float(diff.max()) if count else 0.0))
    flat_index = np.flatnonzero(mismatch)
    for idx in flat_index[:max(0, args.max_report)]:
        coord = np.unravel_index(int(idx), out_shape) if out_shape else (0,)
        print("  下标 %-18s golden=%s actual=%s"
              % (str(tuple(int(c) for c in coord)), golden.flat[idx], actual.flat[idx]))
    if mismatch_count > args.max_report:
        print("  ... 其余 %d 处不一致已省略" % (mismatch_count - args.max_report))
    return 1


if __name__ == "__main__":
    sys.exit(main())
