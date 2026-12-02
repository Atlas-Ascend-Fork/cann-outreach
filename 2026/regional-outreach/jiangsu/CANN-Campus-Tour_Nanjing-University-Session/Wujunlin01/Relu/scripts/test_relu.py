#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Relu 算子 Python 单元测试（离线，无需 NPU）
覆盖:
  1. tiling 分核策略: 与 op_host(TilingFunc)/op_kernel(Init) 的分片逻辑保持镜像，
     校验分片不重叠、无遗漏，尾块正确兜底
  2. 数学正确性: relu(x) = max(0, x) golden 数据生成与校验（float16 下精确）
  3. 二进制落盘/回读一致性（little-endian float16）
  4. ND 4 维布局: 行主序展平顺序与 kernel 的一维分片处理一致
pytest 可直接收集; 也可直接执行: python3 test_relu.py
"""
import os

import numpy as np

# 分片参数镜像自 op_host/relu.cpp 与 op_kernel/relu_kernel.cpp 的分片逻辑:
#   blockLength = ceil(totalLength / aivNum)          （host: TilingFunc 第 3 步）
#   tileLength  = min(blockLength, maxTileLength) 向上对齐 256（host: TilingFunc 第 4/5 步）
#   核内每核区间 [start, start+myLen)，最后一核兜底余量（kernel: Init）
AIV_NUM = 20          # 默认 AIV 核数（Ascend910B），仅用于镜像分片逻辑
ALIGN_LENGTH = 256    # tile 对齐长度，与 op_host/relu.cpp 保持一致
UB_SIZE = 256 * 1024  # 默认 UB 大小（Ascend910B），用于估算 tileLength
PER_ELEM_BYTES = 12   # BUFFER_NUM=2 × (输入+零值+输出，各 2 字节 half)
SHAPE = (2, 4, 8, 32)  # 默认测试 shape [N4, N3, N2, N1]


# ---------- 镜像 host/kernel 的分片逻辑 ----------
def calc_block_length(total_length, aiv_num=AIV_NUM):
    """镜像 host TilingFunc: 每核基准长度（向上取整）"""
    return (total_length + aiv_num - 1) // aiv_num


def calc_tile_length(total_length, aiv_num=AIV_NUM, ub_size=UB_SIZE):
    """镜像 host TilingFunc: tile 长度（blockLength 与 maxTileLength 取小，再向上对齐 256）"""
    block_length = calc_block_length(total_length, aiv_num)
    max_tile_length = int(ub_size * 8 / 10 / PER_ELEM_BYTES)
    max_tile_length = max((max_tile_length // ALIGN_LENGTH) * ALIGN_LENGTH, ALIGN_LENGTH)
    tile_length = min(block_length, max_tile_length)
    return ((tile_length + ALIGN_LENGTH - 1) // ALIGN_LENGTH) * ALIGN_LENGTH


def split_cores(total_length, aiv_num=AIV_NUM):
    """镜像 kernel Init: 返回每核的 (start, length); 超出数据的核长度为 0"""
    block_length = calc_block_length(total_length, aiv_num)
    cores = []
    for i in range(aiv_num):
        start = i * block_length
        length = min(block_length, total_length - start) if start < total_length else 0
        cores.append((start, length))
    return cores


def split_tiles(block_length, tile_length):
    """镜像 kernel Process: 返回核内每片的 (start, length)，尾片按实际长度"""
    tiles = []
    offset = 0
    while offset < block_length:
        length = min(tile_length, block_length - offset)
        tiles.append((offset, length))
        offset += tile_length
    return tiles


# ---------- tiling 单元测试 ----------
def test_core_split_exact():
    """可整除: 每核长度均为 blockLength，连续无缝"""
    total = AIV_NUM * 4096
    cores = split_cores(total)
    assert all(length == 4096 for _, length in cores)
    assert [start for start, _ in cores] == [i * 4096 for i in range(AIV_NUM)]


def test_core_split_with_tail():
    """不可整除: 前核均分，最后一核兜底余量，总量不丢不重"""
    total = AIV_NUM * 4096 + 7
    cores = split_cores(total)
    assert sum(length for _, length in cores) == total
    block_length = calc_block_length(total)
    assert cores[0][1] == block_length
    assert 0 < cores[-1][1] < block_length
    assert cores[-1][0] + cores[-1][1] == total


def test_core_split_coverage():
    """多组总量: 非空核自 0 起连续覆盖，不重叠、无遗漏"""
    for total in [1, 7, 20, 100, 4096, 81927, 20001, 123457]:
        cores = split_cores(total)
        cur = 0
        for start, length in cores:
            if length == 0:
                continue
            assert start == cur, f"gap/overlap at total={total}"
            cur += length
        assert cur == total, f"total coverage failed at total={total}"


def test_tile_length_alignment():
    """tileLength 恒为 256 的倍数且不小于 256"""
    for total in [100, 255, 256, 1000, 50000, 1000000]:
        t = calc_tile_length(total)
        assert t % ALIGN_LENGTH == 0
        assert t >= ALIGN_LENGTH


def test_tile_loop_covers_block():
    """核内分片覆盖完整，尾片长度正确且不超过 tileLength"""
    cases = [(2048, 2048), (2053, 2048), (256, 256), (100, 256), (4096, 512), (1, 256)]
    for block_length, tile_length in cases:
        tiles = split_tiles(block_length, tile_length)
        assert sum(length for _, length in tiles) == block_length, (block_length, tile_length)
        cur = 0
        for start, length in tiles:
            assert start == cur, (block_length, tile_length)
            assert 0 < length <= tile_length
            cur += length


def test_tiling_struct_size():
    """tiling 结构字段宽度: uint32 可表达的总元素上限"""
    max_len = np.iinfo(np.uint32).max
    assert int(np.prod(SHAPE)) < max_len


# ---------- golden 数据生成与校验 ----------
def make_golden(shape=SHAPE, seed=42):
    """生成 float16 随机正负数据; relu 在 fp16 下为精确选择运算, 无舍入误差"""
    rng = np.random.RandomState(seed)
    x = rng.randn(*shape).astype(np.float16)
    y = np.maximum(x, 0).astype(np.float16)
    return x, y


def test_golden_math():
    x, y = make_golden()
    assert np.array_equal(y, np.maximum(x, 0).astype(np.float16))
    assert x.dtype == y.dtype == np.float16
    assert x.shape == y.shape == SHAPE
    # 至少各含正、负元素，覆盖 max 的两种分支
    assert np.any(x > 0) and np.any(x < 0)


def test_golden_edge_values():
    """边界值: 0 / 正 / 负 / 最大 / 最小量级"""
    x = np.array([0.0, 0.5, -0.5, 65504.0, -65504.0, 1e-4, -1e-4, 100.0, -0.001],
                 dtype=np.float16).reshape(1, 1, 1, -1)
    y = np.maximum(x, 0).astype(np.float16)
    expected = np.array([0.0, 0.5, 0.0, 65504.0, 0.0, 1e-4, 0.0, 100.0, 0.0],
                        dtype=np.float16)
    assert np.array_equal(y, expected)


def test_golden_bin_roundtrip():
    """二进制落盘/回读一致性 (little-endian float16)"""
    x, y = make_golden(seed=7)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_y.bin")
    y.tofile(path)
    try:
        loaded = np.fromfile(path, dtype=np.float16).reshape(SHAPE)
        assert np.array_equal(loaded, y)
    finally:
        os.remove(path)


def test_golden_nd4d_layout():
    """ND 4维数据按行主序展平, 与 kernel 的一维分片处理一致"""
    x, y = make_golden(shape=(2, 3, 4, 5), seed=3)
    flat = x.reshape(-1)
    assert flat[0] == x[0, 0, 0, 0]
    assert flat[3 * 4 * 5] == x[1, 0, 0, 0]
    assert flat[-1] == x[1, 2, 3, 4]
    # 输出展平后与逐元素 max(0, x) 一致
    assert np.array_equal(y.reshape(-1), np.maximum(x.reshape(-1), 0).astype(np.float16))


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
