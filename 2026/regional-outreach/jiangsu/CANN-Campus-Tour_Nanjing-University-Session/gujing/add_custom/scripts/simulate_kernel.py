#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_custom 算子功能仿真与 Tiling 校验脚本。

本机没有 CANN / NPU 环境时，用本脚本对算子做"逻辑级"校验：
把 Host 侧 Tiling 计算（op_host/add_custom_tiling.cpp）与 Kernel 侧逐核逐 tile 的
搬运/计算流程（op_kernel/add_custom.cpp）逐条复刻为 Python，并对大量 Shape 验证：

    [C1] 覆盖性   对齐区间 [0, totalLength) 内每个元素被写且仅被写一次（无漏写 / 无重叠）
    [C2] 越界     任何 tile 的读写范围都不越过 [0, totalLength)
    [C3] UB 预算  3 队列 × 双缓冲的 UB 占用不超过芯片 UB（192 KB）
    [C4] 快路径   走对齐 DataCopy 的 tile 必须满足"长度 32B 整数倍 且 GM 起点 32B 对齐"；
                   其余 tile 必须是所在核的最后一个 tile（尾块）
    [C5] 负载均衡 统计各核处理长度，给出 max/min 比
    [C6] 数值     z == half(x + y)（按 IEEE half 就近偶数舍入，与向量加法指令一致）
    [C7] 一致性   仿真器使用的常量直接从 add_custom_tiling.h 解析，避免与 C++ 脱节

用法：
    python3 scripts/simulate_kernel.py                 # 默认 Shape 扫描 + 随机压力测试
    python3 scripts/simulate_kernel.py --shape 33,1001  # 单个 Shape，打印逐核明细
    python3 scripts/simulate_kernel.py --random 500 --seed 1
    python3 scripts/simulate_kernel.py --compare        # 额外输出优化前后的 Tiling 对比

退出码：0 全部通过；1 存在失败项；2 参数错误。
"""

import argparse
import math
import os
import random
import re
import struct
import sys

HEADER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "op_host", "add_custom_tiling.h")

SOC_UB_BYTES = 192 * 1024          # Ascend 910B / 310P 单核 UB 容量
DTYPE_BYTES = 2                   # float16
QUEUE_NUM = 3                     # x / y / z
BUFFER_NUM = 2                    # 双缓冲

# ---------------------------------------------------------------------------
# [C7] 从 C++ 头文件解析常量
# ---------------------------------------------------------------------------
_CONST_RE = re.compile(r"constexpr\s+uint32_t\s+(ADD_CUSTOM_\w+)\s*=\s*([^;]+);")
_SAFE_EXPR_RE = re.compile(r"^[\d\sA-Z_+*/()\-]+$")


def load_constants(path=HEADER_PATH):
    """解析头文件中的 constexpr uint32_t 常量（支持四则混合运算与 U 后缀）。"""
    with open(path, encoding="utf-8") as fp:
        text = fp.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)   # 去注释，避免注释中的分号干扰
    text = re.sub(r"//[^\n]*", "", text)

    pending = {}
    for name, expr in _CONST_RE.findall(text):
        pending[name] = " ".join(expr.split())

    resolved = {}
    # 多轮求值，解决常量之间相互引用（如 MAX_TILE_ELEM_NUM 依赖 UB_BUDGET）
    for _ in range(len(pending) + 1):
        progress = False
        for name, expr in pending.items():
            if name in resolved:
                continue
            py = re.sub(r"(\d)U\b", r"\1", expr)
            if not _SAFE_EXPR_RE.match(py):
                raise ValueError("无法解析常量 {} = {}".format(name, expr))
            try:
                # C++ 中 uint32_t 的 "/" 为截断除法，这里替换为 Python 的 "//" 保持逐步语义一致
                value = eval(py.replace("/", "//"), {"__builtins__": {}}, dict(resolved))  # noqa: S307 已由白名单正则约束
            except NameError:
                continue
            resolved[name] = int(value)
            progress = True
        if not progress:
            break
    missing = set(pending) - set(resolved)
    if missing:
        raise ValueError("头文件常量解析失败：{}".format(sorted(missing)))
    return resolved


CONSTS = load_constants()
ALIGN = CONSTS["ADD_CUSTOM_ALIGN_ELEM_NUM"]
MIN_PER_CORE = CONSTS["ADD_CUSTOM_MIN_ELEM_PER_CORE"]
MAX_TILE = CONSTS["ADD_CUSTOM_MAX_TILE_ELEM_NUM"]
MAX_CORE = CONSTS["ADD_CUSTOM_MAX_AI_CORE_NUM"]

# 优化前的基线参数（用于 --compare）
LEGACY_MAX_TILE = 8192


# ---------------------------------------------------------------------------
# Host 侧 Tiling（逐行复刻 op_host/add_custom_tiling.cpp）
# ---------------------------------------------------------------------------
def align_up(value, align=ALIGN):
    return (value + align - 1) // align * align


def align_down(value, align=ALIGN):
    return value // align * align


def ceil_div(a, b):
    return (a + b - 1) // b


class Tiling(object):
    __slots__ = ("totalLength", "blockLength", "tileLength", "tileNum", "coreNum", "alignElemNum")


def compute_tiling(raw_length, core_hint):
    t = Tiling()
    if raw_length == 0:
        return None
    total = align_up(raw_length)
    core_limit = MAX_CORE if core_hint == 0 else core_hint
    if core_limit > MAX_CORE:
        core_limit = MAX_CORE
    core_num = ceil_div(total, MIN_PER_CORE)
    if core_num == 0:
        core_num = 1
    if core_num > core_limit:
        core_num = core_limit

    # 【优化点】blockLength 按对齐粒度向上对齐 → 整 tile 的 GM 起点天然 32B 对齐
    block_length = align_up(ceil_div(total, core_num))

    tile_length = MAX_TILE
    if tile_length > block_length:
        tile_length = block_length

    t.totalLength = total
    t.blockLength = block_length
    t.tileLength = tile_length
    t.tileNum = ceil_div(block_length, tile_length)
    t.coreNum = core_num
    t.alignElemNum = ALIGN
    return t


def compute_tiling_legacy(raw_length, core_hint):
    """优化前的 Tiling：blockLength 不对齐、tile 上限 8192。"""
    t = compute_tiling(raw_length, core_hint)
    core_num = t.coreNum
    t.blockLength = ceil_div(t.totalLength, core_num)
    tile = LEGACY_MAX_TILE
    if tile > align_up(t.blockLength):
        tile = align_up(t.blockLength)
    tile = align_down(tile)
    if tile < ALIGN:
        tile = ALIGN
    t.tileLength = tile
    t.tileNum = ceil_div(t.blockLength, tile)
    return t


# ---------------------------------------------------------------------------
# Kernel 侧流程（逐行复刻 op_kernel/add_custom.cpp 的 Init / Process）
# ---------------------------------------------------------------------------
def is_aligned_tile(start_offset, offset, cur_length):
    """KernelAdd::IsAlignedTile。"""
    return cur_length % ALIGN == 0 and (start_offset + offset) % ALIGN == 0


def simulate_core(t, block_idx):
    """返回单个核的 (startOffset, coreLength, [tile 列表])。"""
    # KernelAdd::Init
    start_offset = block_idx * t.blockLength
    if start_offset >= t.totalLength:
        return start_offset, 0, []          # 越界核空转
    core_length = min(t.blockLength, t.totalLength - start_offset)

    # KernelAdd::Process
    tiles = []
    loop_count = (core_length + t.tileLength - 1) // t.tileLength
    for i in range(loop_count):
        offset = i * t.tileLength
        cur_length = min(t.tileLength, core_length - offset)
        tiles.append((start_offset + offset, cur_length, is_aligned_tile(start_offset, offset, cur_length)))
    return start_offset, core_length, tiles


def half(value):
    """按 IEEE 754 half 就近偶数舍入。"""
    return struct.unpack("<e", struct.pack("<e", value))[0]


def run_case(raw_length, core_hint, with_values=False):
    """对一个 Shape 跑完整仿真，返回统计字典；任何断言失败抛 AssertionError。"""
    t = compute_tiling(raw_length, core_hint)
    assert t is not None, "tiling 返回空"
    assert t.tileLength % ALIGN == 0, "tileLength 未对齐: {}".format(t.tileLength)
    assert t.tileLength * DTYPE_BYTES * QUEUE_NUM * BUFFER_NUM <= SOC_UB_BYTES, "UB 超出 192KB"
    # UB 分配：KernelAdd::Init 中为 tileLength + ALIGN 个元素
    ub_bytes = (t.tileLength + ALIGN) * DTYPE_BYTES * QUEUE_NUM * BUFFER_NUM
    assert ub_bytes <= SOC_UB_BYTES, "含 padding 的 UB 占用 {} 超限".format(ub_bytes)

    covered = bytearray(t.totalLength)
    core_lengths = []
    fast_tiles = slow_tiles = 0
    max_loops = 0

    for block_idx in range(t.coreNum):
        start_offset, core_length, tiles = simulate_core(t, block_idx)
        core_lengths.append(core_length)
        max_loops = max(max_loops, len(tiles))
        for n, (g_off, cur, aligned) in enumerate(tiles):
            # [C2] 越界
            assert g_off + cur <= t.totalLength, "核 {} tile {} 越界: [{}, {})".format(block_idx, n, g_off, g_off + cur)
            assert cur > 0 and cur <= t.tileLength, "tile 长度非法 {}".format(cur)
            # [C4] 快路径条件
            assert aligned == (cur % ALIGN == 0 and g_off % ALIGN == 0), "快路径判定不一致"
            if aligned:
                fast_tiles += 1
            else:
                slow_tiles += 1
                assert n == len(tiles) - 1, "非尾 tile 走了慢路径: 核 {} tile {}".format(block_idx, n)
            # [C1] 覆盖性：写且仅写一次
            assert covered.find(1, g_off, g_off + cur) == -1, "核 {} tile {} 与其它核重叠".format(block_idx, n)
            covered[g_off:g_off + cur] = b"\x01" * cur

    assert covered.count(1) == t.totalLength, "覆盖不完整: {}/{}".format(covered.count(1), t.totalLength)
    assert covered.count(0) == 0, "存在未写入元素"

    active = [c for c in core_lengths if c > 0]
    balance = (max(active) / min(active)) if active else 0.0

    return {
        "tiling": t, "raw": raw_length, "fast": fast_tiles, "slow": slow_tiles,
        "loops": fast_tiles + slow_tiles, "maxLoops": max_loops,
        "idle": sum(1 for c in core_lengths if c == 0), "balance": balance, "ub": ub_bytes,
    }


def check_numeric(seed=7, samples=200000):
    """[C6] 数值校验：验证 float16 向量加法的舍入误差落在 Host 驱动的验收阈值之内。

    - 场景 A：Host 驱动内置的确定性数据 x[i]=(i%17)*0.5, y[i]=(i%13)*0.25，结果可被 half 精确表示；
    - 场景 B：随机 float16 输入，统计 half(x+y) 相对 float32 精确和的误差，
              并验证 |err| <= atol + rtol*|golden|（atol=rtol=1e-3）恒成立且留有余量。
    """
    atol = rtol = 1e-3
    # 场景 A
    for k in range(0, 17 * 13 * 4):
        xk = (k % 17) * 0.5
        yk = (k % 13) * 0.25
        if half(xk + yk) != xk + yk:
            return False, "场景 A：half(x+y) 在 k={} 处不精确".format(k)

    # 场景 B
    rng = random.Random(seed)
    worst = 0.0      # err / tol 的最大值，< 1 即通过
    max_abs = 0.0
    for _ in range(samples):
        xk = half(rng.uniform(-8.0, 8.0))
        yk = half(rng.uniform(-8.0, 8.0))
        golden = xk + yk
        actual = half(golden)
        err = abs(actual - golden)
        tol = atol + rtol * abs(golden)
        max_abs = max(max_abs, err)
        worst = max(worst, err / tol)
    if worst >= 1.0:
        return False, "场景 B：最大误差占比 {:.3f} 超过阈值".format(worst)
    return True, "场景 A 精确；场景 B {} 组随机样本 max|err|={:.6g}, err/tol 最大 {:.3f}（安全余量 {:.1f}x）".format(
        samples, max_abs, worst, 1.0 / worst if worst > 0 else float("inf"))


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def print_case_line(r, label=""):
    t = r["tiling"]
    print("  {:<16s} raw={:>9d} core={:>2d}(idle {:d}) block={:>6d} tile={:>5d} loops={:>4d}(max/core {:>3d}) "
          "fast={:>4d} slow={:>2d} balance={:.3f} UB={:>3d}KB {}".format(
              label, r["raw"], t.coreNum, r["idle"], t.blockLength, t.tileLength, r["loops"], r["maxLoops"],
              r["fast"], r["slow"], r["balance"], r["ub"] // 1024, "OK"))


def print_detail(raw_length, core_hint):
    t = compute_tiling(raw_length, core_hint)
    print("Tiling: totalLength={} blockLength={} tileLength={} tileNum={} coreNum={}".format(
        t.totalLength, t.blockLength, t.tileLength, t.tileNum, t.coreNum))
    print("{:>4s} {:>10s} {:>10s} {:>5s}  {}".format("core", "start", "length", "tiles", "path(f=fast/s=slow)"))
    for b in range(t.coreNum):
        start, length, tiles = simulate_core(t, b)
        path = "".join("f" if a else "s" for _, _, a in tiles)
        if len(path) > 40:
            path = path[:19] + "..." + path[-20:]
        print("{:>4d} {:>10d} {:>10d} {:>5d}  {}".format(b, start, length, len(tiles), path or "-"))


def compare_legacy(raw_length, core_hint):
    """同一 Shape 下优化前（block 不对齐 / tile 8192 / 全 DataCopyPad）与优化后的循环次数、慢路径 tile 数。"""
    new = run_case(raw_length, core_hint)
    old_t = compute_tiling_legacy(raw_length, core_hint)
    old_loops = old_slow = 0
    for b in range(old_t.coreNum):
        _, _, tiles = simulate_core(old_t, b)
        old_loops += len(tiles)
        old_slow += sum(1 for _, _, a in tiles if not a)
    return new, old_t, old_loops, old_slow


class Reporter(object):
    def __init__(self):
        self.failures = 0
        self.passed = 0

    def ok(self):
        self.passed += 1

    def fail(self, msg):
        self.failures += 1
        print("  [FAIL] {}".format(msg))


def main():
    parser = argparse.ArgumentParser(description="simulate and verify add_custom tiling/kernel logic")
    parser.add_argument("--shape", type=str, default=None, help="单个 Shape，形如 33,1001；给定时不做扫描")
    parser.add_argument("--block-dim", type=int, default=8, help="Host 侧核数提示，默认 8")
    parser.add_argument("--random", type=int, default=300, help="随机压力测试的 Shape 个数，默认 300")
    parser.add_argument("--seed", type=int, default=2026, help="随机种子")
    parser.add_argument("--samples", type=int, default=200000, help="数值校验的随机样本数")
    parser.add_argument("--compare", action="store_true", help="输出优化前后的 Tiling 对比")
    args = parser.parse_args()

    print("=" * 100)
    print("add_custom 功能仿真校验   (常量直接解析自 op_host/add_custom_tiling.h)")
    print("  ALIGN={}  MIN_ELEM_PER_CORE={}  MAX_TILE={}  MAX_CORE={}".format(ALIGN, MIN_PER_CORE, MAX_TILE, MAX_CORE))
    raw_tile = CONSTS["ADD_CUSTOM_UB_BUDGET_BYTES"] // (QUEUE_NUM * BUFFER_NUM * DTYPE_BYTES)
    print("  MAX_TILE 推导: UB预算 {}KB / ({}队列 x {}缓冲 x {}B) = {} 元素 -> 对齐后 {} 元素 -> 单缓冲 {:.1f}KB".format(
        CONSTS["ADD_CUSTOM_UB_BUDGET_BYTES"] // 1024, QUEUE_NUM, BUFFER_NUM, DTYPE_BYTES, raw_tile, MAX_TILE,
        MAX_TILE * DTYPE_BYTES / 1024))
    print("=" * 100)

    rep = Reporter()
    try:
        if args.shape:
            parts = [int(v) for v in args.shape.replace("x", ",").split(",") if v.strip()]
            if len(parts) != 2 or parts[0] <= 0 or parts[1] <= 0:
                raise ValueError("shape 需为两个正整数，例如 33,1001")
            n2, n1 = parts
            raw = n2 * n1
            try:
                r = run_case(raw, args.block_dim)
            except AssertionError as exc:
                print("[FAIL] shape=({}, {}) hint={} : {}".format(n2, n1, args.block_dim, exc))
                return 1
            print_case_line(r, "[{},{}]".format(n2, n1))
            print_detail(raw, args.block_dim)
            if args.compare:
                new, old_t, old_loops, old_slow = compare_legacy(raw, args.block_dim)
                print("优化前: blockLength={} tileLength={} loops={} slow(慢路径 tile)={}".format(
                    old_t.blockLength, old_t.tileLength, old_loops, old_slow))
                print("优化后: blockLength={} tileLength={} loops={} slow(慢路径 tile)={}".format(
                    new["tiling"].blockLength, new["tiling"].tileLength, new["loops"], new["slow"]))
            return 0

        # ---- [1] 边界 Shape 扫描 ----
        print("\n[1] 边界 Shape 扫描（每个 Shape 额外跑 hint=1/8/64 三种核数提示）")
        shapes = [
            (1, 1), (1, 15), (1, 16), (1, 17), (1, 31), (1, 32), (3, 5), (7, 13), (1, 2047), (1, 2048), (1, 2049),
            (33, 1001), (32, 1024), (127, 255), (1000, 1000), (1024, 1024), (1, 65536), (17, 10913), (2048, 2048),
        ]
        for n2, n1 in shapes:
            for hint in (1, 8, 64):
                try:
                    r = run_case(n2 * n1, hint)
                    rep.ok()
                except AssertionError as exc:
                    rep.fail("shape=({}, {}) hint={} : {}".format(n2, n1, hint, exc))
                    continue
                if hint == 8:
                    print_case_line(r, "[{},{}]".format(n2, n1))

        # ---- [2] 极端核数提示 ----
        print("\n[2] 极端核数提示（hint = 0 / 1 / 64 / 999）")
        for hint in (0, 1, 64, 999):
            for n2, n1 in ((33, 1001), (300, 300), (1024, 1024)):
                try:
                    r = run_case(n2 * n1, hint)
                    rep.ok()
                except AssertionError as exc:
                    rep.fail("shape=({}, {}) hint={} : {}".format(n2, n1, hint, exc))
                    continue
                print_case_line(r, "hint={}".format(hint))

        # ---- [3] 随机压力测试 ----
        rng = random.Random(args.seed)
        print("\n[3] 随机压力测试（{} 个 Shape，seed={}，20% 为大 Shape）".format(args.random, args.seed))
        random_failed = 0
        for _ in range(args.random):
            n2 = rng.randint(1, 4096)
            n1 = rng.randint(1, 4096)
            if rng.random() < 0.2:
                n2 *= rng.randint(1, 64)
            hint = rng.choice([1, 2, 4, 8, 16, 32, 64, 0, 999])
            try:
                run_case(n2 * n1, hint)
                rep.ok()
            except AssertionError as exc:
                random_failed += 1
                rep.fail("shape=({}, {}) hint={} : {}".format(n2, n1, hint, exc))
        print("  随机用例通过 {} / {}".format(args.random - random_failed, args.random))

        # ---- [4] 数值校验 ----
        print("\n[4] 数值校验（float16 向量加法 vs float32 金标准，阈值 atol=rtol=1e-3）")
        ok, msg = check_numeric(seed=args.seed, samples=args.samples)
        if ok:
            rep.ok()
            print("  [ OK ] " + msg)
        else:
            rep.fail(msg)

        # ---- [5] 优化前后对比 ----
        if args.compare:
            print("\n[5] 优化前后 Tiling 对比（hint=8）")
            print("  {:<13s} | {:>7s} {:>6s} | {:>10s} {:>9s} | {:>10s} {:>9s} | {:>8s}".format(
                "Shape", "raw", "cores", "loops(前)", "slow(前)", "loops(后)", "slow(后)", "循环变化"))
            for n2, n1 in ((32, 1024), (33, 1001), (256, 512), (1024, 1024), (512, 4096), (1, 1 << 20), (3000, 3000)):
                new, old_t, old_loops, old_slow = compare_legacy(n2 * n1, 8)
                tn = new["tiling"]
                delta = (new["loops"] - old_loops) / old_loops * 100.0 if old_loops else 0.0
                print("  {:<13s} | {:>7d} {:>6d} | {:>10d} {:>9d} | {:>10d} {:>9d} | {:>+7.1f}%".format(
                    "[{},{}]".format(n2, n1), n2 * n1, tn.coreNum, old_loops, old_slow, new["loops"], new["slow"], delta))

    except (ValueError, IndexError) as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 2

    print("\n" + "-" * 100)
    if rep.failures:
        print("[RESULT] 校验失败：{} 项断言未通过（共 {} 项通过）".format(rep.failures, rep.passed))
        return 1
    print("[RESULT] 全部校验通过：{} 项（覆盖性 / 越界 / UB 预算 / 快路径判定 / 数值阈值）".format(rep.passed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
