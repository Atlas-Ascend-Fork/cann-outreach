# ============================================================================
# 结果验证脚本 — add_custom 算子
# ============================================================================
#
# float16 精度容差：
#   z = x + y 为单次向量运算，精确和只舍入一次到 float16，
#   理论上与 golden 逐位一致，此处仅保留小余量覆盖硬件舍入差异：
#   rtol = 1e-3     # 相对容差
#   atol = 1e-3     # 绝对容差
# ============================================================================

import numpy as np
import sys

# 验证参数
dtype = np.float16
rtol = 1e-3          # 相对容差
atol = 1e-3          # 绝对容差


def verify_result(output_path, golden_path):
    output = np.fromfile(output_path, dtype=dtype)
    golden = np.fromfile(golden_path, dtype=dtype)

    if output.shape != golden.shape:
        print(f"Shape mismatch: output {output.shape} vs golden {golden.shape}")
        return False

    output_f32 = output.astype(np.float32)
    golden_f32 = golden.astype(np.float32)

    abs_diff = np.abs(output_f32 - golden_f32)
    rel_diff = abs_diff / (np.abs(golden_f32) + 1e-10)

    max_abs = np.max(abs_diff)
    max_rel = np.max(rel_diff)

    # 逐元素检查
    failing = (abs_diff > atol) & (rel_diff > rtol)
    n_fail = np.sum(failing)
    n_total = golden.size

    if n_fail == 0:
        print(f"Verification PASSED! Shape: {output.shape}")
        print(f"  Max abs diff: {max_abs:.6e}")
        print(f"  Max rel diff: {max_rel:.6e}")
        return True
    else:
        print(f"Verification FAILED!")
        print(f"  Max abs diff: {max_abs:.6e}")
        print(f"  Max rel diff: {max_rel:.6e}")
        print(f"  Mismatch count: {n_fail} / {n_total}")

        # 打印前 5 个不匹配位置
        fail_indices = np.where(failing)[0][:5]
        for idx in fail_indices:
            print(f"  [{idx}] output={output[idx]}, golden={golden[idx]}, "
                  f"diff={abs_diff[idx]:.6e}")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python verify_result.py <output.bin> <golden.bin>")
        sys.exit(1)

    success = verify_result(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
