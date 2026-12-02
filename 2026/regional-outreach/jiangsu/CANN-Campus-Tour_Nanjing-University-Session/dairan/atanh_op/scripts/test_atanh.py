# -*- coding: utf-8 -*-
"""
atanh 算子精度验证脚本

步骤：
  1. 生成 float16、4 维 ND 形状 [N4, N3, N2, N1] 的随机输入数据，
     并计算 numpy 参考输出 np.arctanh(x)；
  2. 将输入搬运到 NPU，调用自定义算子 MyAtanh；
  3. 将输出搬回 CPU，与参考输出逐元素对比，输出最大误差与验证结论。

运行前置条件：
  - 已执行 ./build.sh 完成算子构建，且算子产物已部署到 CANN 环境
    （Host 库与 Kernel 产物放入 CANN 算子库目录）；
  - 已安装与 CANN 版本匹配的 torch、torch_npu 及 numpy；
  - 已加载 CANN 环境变量：source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

用法：
    python3 scripts/test_atanh.py
"""
import numpy as np
import torch
import torch_npu

# 4 维 ND 形状 [N4, N3, N2, N1]，元素总数为 16 的整数倍
SHAPE = (2, 4, 4, 8)
# float16 精度容限
RTOL = 1e-2
ATOL = 1e-2


def make_input():
    """生成 atanh 定义域 (-1, 1) 内的 float16 随机输入"""
    return np.random.uniform(-0.9, 0.9, size=SHAPE).astype(np.float16)


def main():
    # 1. 输入数据与 numpy 参考输出
    x = make_input()
    y_ref = np.arctanh(x).astype(np.float16)

    # 2. 调用自定义算子 MyAtanh
    x_npu = torch.from_numpy(x.copy()).to("npu:0")
    y_npu = torch.ops.npu.my_atanh(x_npu)
    y_out = y_npu.to("cpu").numpy().astype(np.float16)

    # 3. 精度对比（升精度到 float32 计算误差，避免 float16 溢出）
    if y_out.shape != x.shape:
        print("验证结果: FAIL（输出 shape 异常: %s）" % (y_out.shape,))
        return 1

    y_out_f32 = y_out.astype(np.float32)
    y_ref_f32 = y_ref.astype(np.float32)
    max_abs_err = float(np.max(np.abs(y_out_f32 - y_ref_f32)))
    passed = bool(np.allclose(y_out_f32, y_ref_f32, rtol=RTOL, atol=ATOL))

    print("输入 shape: %s, dtype: %s" % (x.shape, x.dtype))
    print("最大绝对误差: %.6f" % max_abs_err)
    print("验证结果: %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
