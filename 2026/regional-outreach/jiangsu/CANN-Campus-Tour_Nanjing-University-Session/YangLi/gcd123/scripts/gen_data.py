#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Generate gcd123 inputs, shape metadata and golden output.

The generated files are consumed by the host executable:
    input/self.bin
    input/other.bin
    input/shape_info.txt
    output/golden.bin
    output/meta.json

All tensor values are float16 integers in [0, 2048] (the exactly representable
integer range of float16 is [-2048, 2048]); a few edge values are injected:
zero, one, equal values and the maximum 2048.
"""

import argparse
import json
import os

import numpy as np

from golden import compute_golden


PRESETS = {
    # name: (self_shape, other_shape, seed)
    "same": ((2, 3, 4, 5), (2, 3, 4, 5), 101),
    "scalar": ((2, 3, 4, 5), (1, 1, 1, 1), 102),
    "broadcast": ((4, 1, 16, 33), (1, 5, 1, 33), 103),
    "edge": ((3, 1, 5, 2), (1, 7, 1, 2), 104),
}


def parse_shape(text):
    parts = [int(x) for x in text.replace("x", ",").split(",") if x.strip()]
    if len(parts) != 4 or any(v <= 0 for v in parts):
        raise argparse.ArgumentTypeError("shape must be 4 positive integers, e.g. 4,1,16,33")
    return tuple(parts)


def make_values(shape, seed, allow_negative=False):
    rng = np.random.default_rng(seed)
    count = int(np.prod(shape))
    values = rng.integers(0, 2049, size=count, dtype=np.int64)

    # Deterministic edge coverage (independent of the random seed).
    edge = [0, 1, 0, 2048, 12, 2047, 6]
    for i, value in enumerate(edge):
        if i < count:
            values[i] = value
    if allow_negative and count > 7:
        values[7] = -values[7]
    if count > 8:
        values[8] = values[0]  # duplicate value, gcd(v, v) = |v|

    return values.reshape(shape).astype(np.float16)


def write_case(self_arr, other_arr, out_dir, preset, seed):
    input_dir = os.path.join(out_dir, "input")
    output_dir = os.path.join(out_dir, "output")
    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    self_arr.tofile(os.path.join(input_dir, "self.bin"))
    other_arr.tofile(os.path.join(input_dir, "other.bin"))

    with open(os.path.join(input_dir, "shape_info.txt"), "w", encoding="utf-8") as f:
        f.write("self  " + " ".join(str(v) for v in self_arr.shape) + "\n")
        f.write("other " + " ".join(str(v) for v in other_arr.shape) + "\n")

    golden = compute_golden(self_arr, other_arr)
    golden.tofile(os.path.join(output_dir, "golden.bin"))

    meta = {
        "preset": preset,
        "seed": seed,
        "self_shape": list(self_arr.shape),
        "other_shape": list(other_arr.shape),
        "out_shape": list(golden.shape),
        "out_numel": int(golden.size),
        "dtype": "float16",
    }
    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print("[gen_data] preset={}, self={}, other={}, out={}, elements={}".format(
        preset, self_arr.shape, other_arr.shape, golden.shape, golden.size))


def main():
    parser = argparse.ArgumentParser(description="generate gcd123 test data")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="broadcast",
                        help="built-in shape preset")
    parser.add_argument("--self", type=parse_shape, default=None,
                        help="override self shape, e.g. 4,1,16,33")
    parser.add_argument("--other", type=parse_shape, default=None,
                        help="override other shape, e.g. 1,5,1,33")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--negative", action="store_true",
                        help="inject a negative value (kernel takes abs)")
    args = parser.parse_args()

    if args.self is not None or args.other is not None:
        if args.self is None or args.other is None:
            parser.error("--self and --other must be given together")
        self_shape, other_shape = args.self, args.other
        seed = args.seed if args.seed is not None else 1000
        preset = "custom"
    else:
        self_shape, other_shape, preset_seed = PRESETS[args.preset]
        seed = args.seed if args.seed is not None else preset_seed
        preset = args.preset

    self_arr = make_values(self_shape, seed, args.negative)
    other_arr = make_values(other_shape, seed + 1, args.negative)
    write_case(self_arr, other_arr, args.out_dir, preset, seed)


if __name__ == "__main__":
    main()
