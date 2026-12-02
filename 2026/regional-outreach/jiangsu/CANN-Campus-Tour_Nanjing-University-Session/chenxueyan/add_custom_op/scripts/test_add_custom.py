# -*- coding: utf-8 -*-
"""
add_custom 自定义算子功能验证脚本

使用前提：
1. 昇腾环境已配置（ASCEND_HOME 已设置），已安装 torch、torch_npu 及 numpy
2. 已执行 bash build.sh，产物已拷贝至 $CANN_PATH/opp/custom
3. 已设置环境变量：
   export ASCEND_CUSTOM_OPP_PATH=$CANN_PATH/opp/custom

运行：
   python scripts/test_add_custom.py
"""
import ctypes
import os

import torch
import torch_npu


def get_cann_path():
    """获取 CANN toolkit 安装路径"""
    ascend_home = os.environ.get("ASCEND_HOME")
    if ascend_home:
        return os.path.join(ascend_home, "ascend-toolkit", "latest")
    return "/usr/local/Ascend/ascend-toolkit/latest"


def load_custom_op_host_so():
    """加载 host 侧动态库（tiling 与算子注册代码）"""
    cann_path = get_cann_path()
    so_path = os.path.join(cann_path, "opp", "custom", "op_host", "libadd_custom_host.so")
    if not os.path.exists(so_path):
        raise FileNotFoundError("未找到 %s，请先执行 bash build.sh" % so_path)
    ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
    print("[INFO] 已加载 host 侧动态库: %s" % so_path)


def call_custom_op(x, y):
    """调用自定义算子：CANN 自定义算子通过 npu_<op_name> 暴露"""
    if hasattr(torch_npu, "npu_add_custom"):
        return torch_npu.npu_add_custom(x, y)
    # 兜底：通过 torch.ops 调用
    return torch.ops.npu.add_custom(x, y)


def check(shape):
    """单个 shape 的验证：NPU 结果与 CPU 参考结果比对"""
    x_cpu = torch.randn(*shape, dtype=torch.float16)
    y_cpu = torch.randn(*shape, dtype=torch.float16)
    x = x_cpu.to("npu")
    y = y_cpu.to("npu")

    z = call_custom_op(x, y)
    expect = x_cpu + y_cpu

    diff = (z.cpu().float() - expect.float()).abs()
    max_diff = float(diff.max())
    ok = bool(torch.allclose(z.cpu().float(), expect.float(), rtol=1e-2, atol=1e-2))
    print("[INFO] shape=%s max_abs_diff=%.6f %s" % (list(shape), max_diff, "PASS" if ok else "FAIL"))
    return ok


def main():
    load_custom_op_host_so()
    shapes = [(4, 4), (1, 1024), (16, 4096)]
    results = [check(s) for s in shapes]
    torch.npu.synchronize()
    if all(results):
        print("[PASS] add_custom 算子验证通过")
    else:
        raise RuntimeError("add_custom 算子验证失败")


if __name__ == "__main__":
    main()
