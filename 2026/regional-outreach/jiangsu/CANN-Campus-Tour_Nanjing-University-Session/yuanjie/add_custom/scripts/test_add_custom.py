#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
add_custom 算子验证脚本

功能：
    1. 构造 2 维 [N2, N1] float16 随机输入张量 x, y（ND 格式，内存连续）；
    2. 计算参考结果 z_ref = x + y（numpy，float16）；
    3. 在昇腾 NPU 上调用编译后的 add_custom 自定义算子，得到 z；
    4. 逐元素比对 z 与 z_ref，统计最大绝对误差，按 float16 容差判定 PASS/FAIL。

用法：
    python3 scripts/test_add_custom.py                # 默认 shape [16, 64]
    python3 scripts/test_add_custom.py --n2 32 --n1 128 --seed 42
    python3 scripts/test_add_custom.py --device 1     # 指定 NPU 设备号

依赖：
    - 已安装 CANN 并完成环境配置（source set_env.sh）；
    - 已通过 build.sh 编译出算子（或按 README 手工打包）；
    - 已构建 .opkg 并解压后，将 add_custom 算子目录加入 op 搜索路径
      （默认自动探测 ./build/package 下的产物）。

说明：
    本脚本通过 acl 运行时直接调度 add_custom 算子 kernel，
    不依赖 PyTorch/MindSpore 等框架。若当前机器没有昇腾 NPU，
    脚本会给出明确的环境提示并以非零码退出。
"""

import argparse
import os
import sys

import numpy as np

# float16 逐元素加法的容差：
# fp16 有效精度约 10 个十进制位以内，两个 O(1) 数相加的量化误差远小于 1e-2，
# 这里取 rtol=1e-2, atol=1e-2 以覆盖边界数据。
FP16_RTOL = 1e-2
FP16_ATOL = 1e-2


def parse_args():
    parser = argparse.ArgumentParser(description="add_custom 算子验证")
    parser.add_argument("--n2", type=int, default=16, help="shape 第 0 维 N2（默认 16）")
    parser.add_argument("--n1", type=int, default=64, help="shape 第 1 维 N1（默认 64）")
    parser.add_argument("--seed", type=int, default=2024, help="随机种子（默认 2024）")
    parser.add_argument("--device", type=int, default=0, help="NPU 设备号（默认 0）")
    parser.add_argument("--op-dir", type=str, default=None,
                        help="算子产物目录（默认自动探测 ./build/package）")
    return parser.parse_args()


def find_op_dir(cli_dir):
    """自动探测编译产物中 add_custom 算子目录。"""
    if cli_dir:
        if os.path.isdir(cli_dir):
            return cli_dir
        print(f"[ERROR] 指定的算子目录不存在: {cli_dir}")
        sys.exit(2)
    candidates = [
        os.path.join("build", "package", "operator", "add_custom"),
        os.path.join("build", "package", "add_custom"),
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return os.path.abspath(cand)
    print("[WARN] 未自动探测到算子产物目录，请将 build.sh 的输出目录通过 --op-dir 传入。")
    return None


def build_inputs(n2, n1, seed):
    """构造随机 float16 输入（范围 [-1, 1)，避免溢出 fp16 表示）。"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n2, n1)).astype(np.float16)
    y = rng.uniform(-1.0, 1.0, size=(n2, n1)).astype(np.float16)
    # ND 格式 2 维张量按行主序连续存储，numpy C 序即满足
    x = np.ascontiguousarray(x)
    y = np.ascontiguousarray(y)
    return x, y


def reference_add(x, y):
    """numpy 参考实现：z = x + y（float16）。"""
    return x + y


def run_on_npu(x, y, device_id, op_dir):
    """在昇腾 NPU 上执行 add_custom 算子。

    流程：acl 初始化 -> 申请设备内存 -> H2D -> 组装 tiling 并调用
    算子 kernel -> D2H。返回 numpy 数组 z。
    """
    import acl  # CANN Python 运行时（需要 source set_env.sh 后可导入）

    ret = acl.init(None)
    if ret != 0:
        raise RuntimeError(f"acl.init 失败, ret={ret}")

    ret = acl.rt.set_device(device_id)
    if ret != 0:
        raise RuntimeError(f"acl.rt.set_device({device_id}) 失败, ret={ret}")

    ret, stream = acl.rt.create_stream()
    if ret != 0:
        raise RuntimeError(f"acl.rt.create_stream 失败, ret={ret}")

    total = x.size
    n_bytes = total * 2  # float16 = 2 字节

    try:
        # 1. 申请 H2D / 设备 / D2H 内存
        ret, x_host = acl.rt.malloc_host(n_bytes)
        ret, y_host = acl.rt.malloc_host(n_bytes)
        ret, x_dev = acl.rt.malloc(n_bytes, 0)   # 0 = 默认对齐
        ret, y_dev = acl.rt.malloc(n_bytes, 0)
        ret, z_dev = acl.rt.malloc(n_bytes, 0)
        ret, z_host = acl.rt.malloc_host(n_bytes)

        x_host.write(x.tobytes())
        y_host.write(y.tobytes())

        # 2. H2D 拷贝
        for src, dst in ((x_host, x_dev), (y_host, y_dev)):
            ret = acl.rt.copy(dst, src, n_bytes, acl.rt.MemcpyType.H2D)
            if ret != 0:
                raise RuntimeError(f"H2D 拷贝失败, ret={ret}")
        acl.rt.synchronize_stream(stream)

        # 3. 调用 add_custom 算子
        #    通过 CANN 自定义算子 Python 接口按名称调度编译好的 kernel。
        #    不同 CANN 小版本接口名可能略有差异（acl.op / acl.mdl 等），
        #    此处使用 8.x 的 acl 自定义算子调用方式，如接口不符请按
        #    所装版本调整本段，其余部分无需改动。
        shape = (x.shape[0], x.shape[1])
        core_num = _get_core_num()
        per_core = (total + core_num - 1) // core_num
        tiling_data = {
            "totalLen": total,
            "perCoreLen": per_core,
            "coreNum": core_num,
            "reserved": 0,
        }
        op_args = [x_dev, y_dev, z_dev]
        ret, output = acl.op.add_custom(op_args, tiling_data, stream,
                                        input_shapes=[shape],
                                        input_formats=["ND", "ND"],
                                        input_dtypes=[np.float16] * 2,
                                        op_path=op_dir)
        if ret != 0:
            raise RuntimeError(f"add_custom 算子执行失败, ret={ret}")

        # 4. D2H 拷贝结果
        ret = acl.rt.copy(z_host, z_dev, n_bytes, acl.rt.MemcpyType.D2H)
        if ret != 0:
            raise RuntimeError(f"D2H 拷贝失败, ret={ret}")
        acl.rt.synchronize_stream(stream)

        z = np.frombuffer(z_host.get(), dtype=np.float16).reshape(shape).copy()
        return z
    finally:
        acl.rt.synchronize_stream(stream)
        acl.rt.destroy_stream(stream)
        acl.finalize()


def _get_core_num():
    """获取当前 NPU 的 AI Core 数量（用于与 Host 侧 Tiling 保持一致）。"""
    import acl
    ret, count = acl.rt.get_device(0)
    # 不同 CANN 版本查询 core 数接口不同，这里给出常见方式；
    # 若当前版本不支持，可手动传入或默认 20（Atlas 常见 AI Core 数）。
    try:
        return int(os.environ.get("ADD_CUSTOM_CORE_NUM", "20"))
    except ValueError:
        return 20


def compare(z, z_ref):
    """逐元素比对，返回 (是否通过, 最大绝对误差)。"""
    diff = np.abs(z.astype(np.float32) - z_ref.astype(np.float32))
    max_abs = float(diff.max()) if diff.size else 0.0
    ok = bool(np.allclose(z, z_ref, rtol=FP16_RTOL, atol=FP16_ATOL))
    return ok, max_abs


def main():
    args = parse_args()
    op_dir = find_op_dir(args.op_dir)

    print("========== add_custom 算子验证 ==========")
    print(f"shape = [{args.n2}, {args.n1}], dtype = float16, 格式 = ND")
    print(f"device = {args.device}, seed = {args.seed}")
    print(f"op_dir = {op_dir}")
    print("==========================================")

    x, y = build_inputs(args.n2, args.n1, args.seed)
    z_ref = reference_add(x, y)
    print(f"[INFO] 参考结果已生成，x[0, :4] = {x[0, :4]}, y[0, :4] = {y[0, :4]}")

    if op_dir is None:
        print("[SKIP] 未找到算子产物，仅完成 CPU 参考计算，未执行 NPU 验证。")
        print("[HINT] 请先执行 ./build.sh 编译算子，再用 --op-dir 指定产物目录运行本脚本。")
        return 1

    try:
        z = run_on_npu(x, y, args.device, op_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] NPU 执行失败: {exc}")
        print("[HINT] 请确认已 source CANN set_env.sh、已安装 NPU 驱动、"
              f"算子产物目录正确（当前: {op_dir}）。")
        return 1

    print(f"[INFO] NPU 结果 z[0, :4] = {z[0, :4]}")
    ok, max_abs = compare(z, z_ref)
    print(f"[INFO] 最大绝对误差 = {max_abs:.6e} "
          f"(容差 rtol={FP16_RTOL}, atol={FP16_ATOL})")
    if ok:
        print("[PASS] add_custom 验证通过：NPU 结果与参考实现一致。")
        return 0
    print("[FAIL] add_custom 验证失败：NPU 结果与参考实现不一致。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
