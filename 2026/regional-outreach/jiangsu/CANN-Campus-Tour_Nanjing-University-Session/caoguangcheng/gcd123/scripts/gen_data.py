#!/usr/bin/env python3
# ======================================================================
# gcd123 测试数据生成脚本
#
# 生成 float16 二进制输入文件与期望输出文件，供 verify_result.py 使用：
#   input_self.bin    输入 self
#   input_other.bin   输入 other
#   expect_out.bin    期望输出（numpy 广播后逐元素 gcd）
#
# 用法：
#   python3 gen_data.py [N4 N3 N2 N1 [self_last_dim [other_last_dim]]]
#   默认：N4=4 N3=2 N2=3 N1=8，self/other 均为全 Shape（不广播）
#   例如生成 self 最后一维广播的情形：python3 gen_data.py 4 2 3 8 1 8
# ======================================================================
import os
import sys
import numpy as np

def broadcast_shape(a, b):
    return [max(x, y) if x != 1 or y != 1 else 1 for x, y in zip(a, b)]

def main():
    n4, n3, n2, n1 = 4, 2, 3, 8
    self_last, other_last = n1, n1

    if len(sys.argv) >= 5:
        n4, n3, n2, n1 = map(int, sys.argv[1:5])
    if len(sys.argv) == 7:
        self_last, other_last = int(sys.argv[5]), int(sys.argv[6])

    self_shape = (n4, n3, n2, self_last)
    other_shape = (n4, n3, n2, other_last)
    out_shape = tuple(broadcast_shape(self_shape, other_shape))

    rng = np.random.default_rng(20241129)
    # 非负整数（float16 精度范围内），最大 30000 < 2^15，便于整数化
    self_data = rng.integers(1, 30000, size=self_shape).astype(np.float16)
    other_data = rng.integers(1, 30000, size=other_shape).astype(np.float16)

    expect_out = np.gcd(self_data.astype(np.int64),
                        other_data.astype(np.int64)).reshape(out_shape).astype(np.float16)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    self_data.tofile(os.path.join(out_dir, "input_self.bin"))
    other_data.tofile(os.path.join(out_dir, "input_other.bin"))
    expect_out.tofile(os.path.join(out_dir, "expect_out.bin"))

    print("[gen_data] self  shape = %s -> input_self.bin" % (self_shape,))
    print("[gen_data] other shape = %s -> input_other.bin" % (other_shape,))
    print("[gen_data] out   shape = %s -> expect_out.bin" % (out_shape,))

if __name__ == "__main__":
    main()
