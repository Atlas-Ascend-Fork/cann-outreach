# ============================================================================
# add_custom 结果验证脚本
# ============================================================================
#
# 对比 kernel 输出与 golden 输出，超差报 FAILED。
# 用法：
#   python3 verify_result.py <output.bin> <golden.bin>
# ============================================================================

import numpy as np
import sys

# 验证参数
dtype = np.float16  # 数据类型，需与 gen_data.py 和 add_custom.asc 保持一致
rtol = 1e-3  # 相对容差（float16 精度）
atol = 1e-3  # 绝对容差（float16 精度）


def verify_result(output_path, golden_path):
    output = np.fromfile(output_path, dtype=dtype)
    golden = np.fromfile(golden_path, dtype=dtype)

    if output.shape != golden.shape:
        print(f"Shape mismatch: output {output.shape} vs golden {golden.shape}")
        return False

    if np.allclose(output, golden, rtol=rtol, atol=atol):
        print(f"Verification PASSED! Shape: {output.shape}")
        print(f"Max diff: {np.max(np.abs(output - golden))}")
        return True
    else:
        diff = np.abs(output - golden)
        print("Verification FAILED!")
        print(f"Max diff: {np.max(diff)}, Mean diff: {np.mean(diff)}")
        mismatches = np.where(diff > atol + rtol * np.abs(golden))[0]
        print(f"Mismatch count: {len(mismatches)} / {len(golden)}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output.bin> <golden.bin>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
