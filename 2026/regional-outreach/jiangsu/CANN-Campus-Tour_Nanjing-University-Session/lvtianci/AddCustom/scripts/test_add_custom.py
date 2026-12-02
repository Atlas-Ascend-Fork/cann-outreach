#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子 Python 单元测试（不依赖 NPU / CANN）"""
import os
import numpy as np

BLOCK_DIM = 8
TILE_LENGTH = 128
SHAPE = (8, 2048)


def split_cores(total_length, block_dim=BLOCK_DIM):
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
    tiles = []
    offset = 0
    while offset < block_length:
        length = min(tile_length, block_length - offset)
        tiles.append((offset, length))
        offset += tile_length
    return tiles


def test_core_split_exact():
    cores = split_cores(8 * 2048)
    assert all(length == 2048 for _, length in cores)
    assert [start for start, _ in cores] == [i * 2048 for i in range(8)]


def test_core_split_with_tail():
    total = 8 * 2048 + 5
    cores = split_cores(total)
    assert sum(length for _, length in cores) == total
    assert cores[0][1] == total // BLOCK_DIM
    assert cores[-1][1] == total - (BLOCK_DIM - 1) * (total // BLOCK_DIM)


def test_core_split_coverage():
    for total in [8, 16, 100, 4096, 16384, 20001, 123457]:
        cores = split_cores(total)
        assert sum(length for _, length in cores) == total
        for i in range(1, len(cores)):
            prev_start, prev_len = cores[i - 1]
            start, _ = cores[i]
            assert start == prev_start + prev_len


def test_tile_loop_covers_block():
    for block_length in [128, 2048, 2053, 1, 129]:
        tiles = split_tiles(block_length)
        assert sum(length for _, length in tiles) == block_length
        for i in range(1, len(tiles)):
            prev_start, prev_len = tiles[i - 1]
            start, _ = tiles[i]
            assert start == prev_start + prev_len
        assert all(0 < length <= TILE_LENGTH for _, length in tiles)


def make_golden(shape=SHAPE, seed=42):
    rng = np.random.RandomState(seed)
    x = (rng.randint(0, 100, size=shape) / 4.0).astype(np.float16)
    y = (rng.randint(0, 100, size=shape) / 4.0).astype(np.float16)
    z = (x + y).astype(np.float16)
    return x, y, z


def test_golden_math():
    x, y, z = make_golden()
    assert np.array_equal(z, (x + y).astype(np.float16))
    assert x.dtype == y.dtype == z.dtype == np.float16
    assert x.shape == y.shape == z.shape == SHAPE


def test_golden_bin_roundtrip():
    x, _, _ = make_golden(seed=7)
    path = os.path.join(os.path.dirname(__file__), "golden_x.bin")
    x.tofile(path)
    try:
        loaded = np.fromfile(path, dtype=np.float16).reshape(SHAPE)
        assert np.array_equal(loaded, x)
    finally:
        os.remove(path)


def test_golden_bin_layout():
    x, _, _ = make_golden(shape=(3, 5), seed=3)
    flat = x.reshape(-1)
    assert flat[0] == x[0, 0] and flat[5] == x[1, 0]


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
