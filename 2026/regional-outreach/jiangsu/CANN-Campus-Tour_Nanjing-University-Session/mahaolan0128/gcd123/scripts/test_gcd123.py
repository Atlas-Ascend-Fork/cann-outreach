"""
Gcd123 算子功能验证脚本

前提:
  1. 自定义算子 run 包已安装 (build.sh 完成)
  2. 本机有可用 NPU, 并已 source CANN 环境
  3. aclnn Python 接口可用 (import aclnn)

用法: python3 scripts/test_gcd123.py
说明: 不同 CANN 版本 aclnn python 接口的细节可能略有差异,
     若报错请按本版本 aclnn python 接口文档微调 tensor 创建方式。
"""
import numpy as np
import acl
import aclrt
import aclnn


def cpu_gcd(a, b):
    """参考实现: CPU 上求最大公约数(对输入先截断取整再取绝对值)"""
    a, b = abs(int(a)), abs(int(b))
    while b:
        a, b = b, a % b
    return a


def main():
    device_id = 0
    ret = acl.init(None)
    assert ret == 0, "acl.init failed: %s" % ret
    aclrt.set_device(device_id)
    stream = aclrt.create_stream()

    # 4 维 broadcast 场景:
    #   self  [2, 1, 4, 32]
    #   other [4, 8, 4, 32]
    #   out   [2, 8, 4, 32]  (broadcast 结果)
    # 值取 1..100 的整数, 保证 float16 精确表示且 GCD 结果可精确表示
    self_np = np.random.randint(1, 101, size=(2, 1, 4, 32)).astype(np.float16)
    other_np = np.random.randint(1, 101, size=(4, 8, 4, 32)).astype(np.float16)

    ref = np.vectorize(cpu_gcd)(
        np.broadcast_to(self_np.astype(np.int32), (2, 8, 4, 32)),
        other_np.astype(np.int32),
    ).astype(np.float16)

    def to_device(arr):
        dev = aclrt.malloc(arr.nbytes)
        aclrt.memcpy(dev, arr, arr.nbytes)
        return dev

    x_dev = to_device(self_np)
    o_dev = to_device(other_np)
    d_dev = aclrt.malloc(ref.nbytes)

    ret, workspace, executor = aclnn.gcd123(x_dev, o_dev, d_dev, stream)
    assert ret == 0, "aclnn.gcd123 failed: %s" % ret
    aclrt.synchronize_stream(stream)

    got = np.empty((2, 8, 4, 32), dtype=np.float16)
    aclrt.memcpy(got, d_dev, got.nbytes)

    if np.array_equal(got, ref):
        print("PASS: gcd123 output matches CPU reference, out.shape =", got.shape)
    else:
        diff = np.where(got != ref)
        print("FAIL: mismatch at %d positions, first few:" % len(diff[0]))
        for idx in zip(*diff)[:5]:
            print("  index", idx, "got", got[idx], "expected", ref[idx])

    aclrt.free(d_dev)
    aclrt.free(o_dev)
    aclrt.free(x_dev)
    aclrt.synchronize_device()


if __name__ == "__main__":
    main()
