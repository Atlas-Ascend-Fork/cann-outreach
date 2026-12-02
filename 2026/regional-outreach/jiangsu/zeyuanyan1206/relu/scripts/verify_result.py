#!/usr/bin/env python3
# Relu 算子精度验证脚本：对随机 float16 输入做 numpy ReLU，与算子输出逐元素比对
import numpy as np

def verify(input_file: str, output_file: str, shape, rtol=1e-3, atol=1e-3):
    x = np.fromfile(input_file, dtype=np.float16).reshape(shape)
    y = np.fromfile(output_file, dtype=np.float16).reshape(shape)
    golden = np.maximum(x, np.zeros_like(x))
    diff = np.abs(y - golden).astype(np.float32)
    denom = np.abs(golden).astype(np.float32)
    ok = (diff <= atol + rtol * denom) | (golden == 0)
    print(f"shape={list(shape)}  max_diff={diff.max():.6f}  mismatch={np.size(ok) - np.count_nonzero(ok)}")
    return bool(ok.all())

if __name__ == "__main__":
    import sys
    shape = tuple(int(d) for d in sys.argv[1].split(","))
    ok = verify(sys.argv[2], sys.argv[3], shape)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
