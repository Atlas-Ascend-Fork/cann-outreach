#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子 Python 单元测试
覆盖:
  1. tiling 分核策略: 与 op_host(BLOCK_DIM=8)/op_kernel(TILE_LENGTH=128) 的实现逻辑
     保持镜像, 校验分片不重叠、无遗漏, 尾块正确兜底
  2. 数学正确性: golden 数据生成与校验 (y = max(0, x), float16, 含边界值)
  3. 4维 shape [N4, N3, N2, N1] ND 行主序展平一致性
pytest 可直接收集; 也可直接执行: python3 test_relu.py
"""
import os
import numpy as np

BLOCK_DIM = 8           # 与 op_host/relu.cpp 中 BLOCK_DIM 一致
TILE_LENGTH = 128       # 与 op_kernel/relu.cpp 中 TILE_LENGTH 一致
SHAPE = (2, 4, 8, 2048)          # 默认测试 shape [N4, N3, N2, N1]
TOTAL_LENGTH = 2 * 4 * 8 * 2048  # 131072, 可被 8 核整除


# ---------- 镜像 kernel Init 的分核逻辑 ----------
def split_cores(total_length, block_dim=BLOCK_DIM):
    """按 kernel Init 逻辑返回每核的 (start, length); 最后一核兜底余量"""
    block_per_core = total_length // block_dim
    cores = []
    for i in range(block_dim):
        start = i * block_per_core
        length = block_per_core
        if i == block_dim - 1:
            length = total_length - start
        cores.append((start, length))
    return cores


def split_tiles(block_length, tile_length=TILE_LENGTH):
    """按 kernel Process 逻辑返回每片的 (start, length)"""
    tiles = []
    offset = 0
    while offset < block_length:
        length = min(tile_length, block_length - offset)
        tiles.append((offset, length))
        offset += tile_length
    return tiles


# ---------- tiling 单元测试 ----------
def test_core_split_exact():
    """131072 可被 8 核整除: 每核 16384, 连续无缝"""
    cores = split_cores(TOTAL_LENGTH)
    assert all(length == TOTAL_LENGTH // 8 for _, length in cores)
    assert [start for start, _ in cores] == [i * (TOTAL_LENGTH // 8) for i in range(8)]


def test_core_split_with_tail():
    """不能整除时: 前核均分, 最后一核兜底, 总量不丢不重"""
    total = TOTAL_LENGTH + 5
    cores = split_cores(total)
    assert sum(length for _, length in cores) == total
    assert cores[0][1] == total // BLOCK_DIM
    assert cores[-1][1] == total - (BLOCK_DIM - 1) * (total // BLOCK_DIM)


def test_core_split_coverage():
    """随机总量 (含多种 4 维 shape 乘积): 分片不重叠、无遗漏且连续"""
    for total in [16, 128, 4096, 131072, 20001, 123457, 3 * 5 * 7 * 11, 1 * 2 * 3 * 4]:
        cores = split_cores(total)
        assert sum(length for _, length in cores) == total, f"total={total}"
        for i in range(1, len(cores)):
            prev_start, prev_len = cores[i - 1]
            start, _ = cores[i]
            assert start == prev_start + prev_len, f"gap/overlap at total={total}"


def test_tile_loop_covers_block():
    """每核内分片(128/片)覆盖完整, 尾片长度正确"""
    for block_length in [128, 16384, 2053, 1, 129]:
        tiles = split_tiles(block_length)
        assert sum(length for _, length in tiles) == block_length
        for i in range(1, len(tiles)):
            prev_start, prev_len = tiles[i - 1]
            start, _ = tiles[i]
            assert start == prev_start + prev_len
        # 每片不超过 TILE_LENGTH, 整片恰为 TILE_LENGTH
        assert all(0 < length <= TILE_LENGTH for _, length in tiles)


def test_tiling_struct_size():
    """tiling 结构字段宽度: uint32 可表达的总元素上限"""
    max_len = np.iinfo(np.uint32).max
    assert TOTAL_LENGTH < max_len


# ---------- golden 数据生成与校验 ----------
def make_golden(shape=SHAPE, seed=42):
    """生成含负值与正值的随机 float16 数据; y = max(0, x) 为逐元素取值, 无舍入误差"""
    rng = np.random.RandomState(seed)
    x = (rng.randint(-100, 100, size=shape) / 4.0).astype(np.float16)
    y = np.maximum(x, np.float16(0)).astype(np.float16)
    return x, y


def test_golden_math():
    x, y = make_golden()
    assert np.array_equal(y, np.maximum(x, np.float16(0)))
    assert x.dtype == y.dtype == np.float16
    assert x.shape == y.shape == SHAPE


def test_golden_boundary_values():
    """边界值: 负数归零, 零/最大正数/最小负数 行为正确"""
    x = np.array([[-0.0, 0.0, 65504.0, -65504.0, 3.5, -3.5, 0.25, -0.25]], dtype=np.float16)
    y = np.maximum(x, np.float16(0))
    assert y[0, 0] == 0.0
    assert y[0, 1] == 0.0
    assert y[0, 2] == 65504.0
    assert y[0, 3] == 0.0
    assert y[0, 4] == 3.5
    assert y[0, 5] == 0.0
    assert y[0, 6] == 0.25
    assert y[0, 7] == 0.0


def test_golden_bin_roundtrip():
    """二进制落盘/回读一致性 (little-endian float16)"""
    x, _ = make_golden(seed=7)
    path = os.path.join(os.path.dirname(__file__), "golden_x.bin")
    x.tofile(path)
    try:
        loaded = np.fromfile(path, dtype=np.float16).reshape(SHAPE)
        assert np.array_equal(loaded, x)
    finally:
        os.remove(path)


def test_golden_nd4d_layout():
    """ND 4维数据按行主序展平, 与 kernel 的一维分片处理一致"""
    x, _ = make_golden(shape=(3, 2, 4, 5), seed=3)
    flat = x.reshape(-1)
    assert flat[0] == x[0, 0, 0, 0]
    assert flat[4] == x[0, 0, 0, 4]
    assert flat[20] == x[0, 1, 0, 0]
    assert flat[119] == x[2, 1, 3, 4]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} tests passed")
    raise SystemExit(1 if failed else 0)
