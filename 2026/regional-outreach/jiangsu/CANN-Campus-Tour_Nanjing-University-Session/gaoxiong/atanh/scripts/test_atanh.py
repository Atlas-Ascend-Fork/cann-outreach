#!/usr/bin/env python3
"""atanh 算子离线精度校验工具（仅依赖 numpy，不需要昇腾设备）。

用法示例：
  python3 scripts/test_atanh.py --gen-data build/data
  python3 scripts/test_atanh.py --compare build/data/golden_y.bin output_y.bin
  python3 scripts/test_atanh.py --self-check
"""

import argparse
import os
import sys

try:
    import numpy as np
except ImportError:
    sys.stderr.write('[FAIL] 缺少 numpy，请先安装：python3 -m pip install numpy\n')
    raise SystemExit(3)

DEFAULT_RTOL = 1e-3
DEFAULT_ATOL = 1e-3
INPUT_MIN = -0.99
INPUT_MAX = 0.99
SAMPLE_COUNT = 5
SEED = 20240101

_DTYPE_ALIASES = {
    'float16': np.dtype(np.float16),
    'fp16': np.dtype(np.float16),
    'half': np.dtype(np.float16),
    'float32': np.dtype(np.float32),
    'fp32': np.dtype(np.float32),
}


def resolve_dtype(name):
    key = str(name).strip().lower()
    if key not in _DTYPE_ALIASES:
        sys.stderr.write('[FAIL] 不支持的 --dtype %r，可选：%s\n'
                         % (name, ', '.join(sorted(_DTYPE_ALIASES))))
        raise SystemExit(2)
    return _DTYPE_ALIASES[key]


def make_data(shape, dtype, seed=SEED):
    """生成 (-0.99, 0.99) 均匀分布的输入，以及按 float64 计算的 golden。"""
    rng = np.random.default_rng(seed)
    x_reference = rng.uniform(INPUT_MIN, INPUT_MAX, size=shape)
    x = x_reference.astype(dtype)
    golden = np.arctanh(x.astype(np.float64)).astype(dtype)
    return x, golden


def to_bytes(array, dtype):
    return np.ascontiguousarray(array.astype(dtype)).tobytes()


def from_bytes(raw, dtype):
    return np.frombuffer(raw, dtype=dtype)


def write_bin(path, array, dtype):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'wb') as handle:
        handle.write(to_bytes(array, dtype))
    return os.path.getsize(path)


def read_bin(path, dtype):
    if not os.path.isfile(path):
        sys.stderr.write('[FAIL] 文件不存在: %s\n' % path)
        raise SystemExit(2)
    with open(path, 'rb') as handle:
        raw = handle.read()
    itemsize = dtype.itemsize
    if len(raw) == 0:
        sys.stderr.write('[FAIL] 文件为空: %s\n' % path)
        raise SystemExit(2)
    if len(raw) % itemsize != 0:
        sys.stderr.write('[FAIL] 文件长度 %d 不是 %s 元素大小 %d 的整数倍: %s\n'
                         % (len(raw), dtype.name, itemsize, path))
        raise SystemExit(2)
    return from_bytes(raw, dtype)


def evaluate(golden, actual, rtol, atol):
    """按 |golden-actual| <= atol + rtol*|golden| 逐元素统计误差。"""
    g = np.ravel(golden.astype(np.float64))
    a = np.ravel(actual.astype(np.float64))
    diff = np.abs(a - g)
    abs_g = np.abs(g)
    rel = np.zeros_like(diff)
    np.divide(diff, abs_g, out=rel, where=abs_g > 0.0)
    rel = np.where((abs_g == 0.0) & (diff > 0.0), np.inf, rel)
    bad = diff > (atol + rtol * abs_g)
    stats = {
        'count': int(g.size),
        'max_abs': float(diff.max()) if g.size else 0.0,
        'max_rel': float(rel.max()) if g.size else 0.0,
        'bad': int(np.count_nonzero(bad)),
    }
    if g.size:
        worst = int(np.argmax(diff))
        stats['worst_golden'] = float(g.ravel()[worst])
        stats['worst_actual'] = float(a.ravel()[worst])
    return stats


def report(stats, rtol, atol, golden_path=None, actual_path=None):
    print('元素个数        : %d' % stats['count'])
    if golden_path is not None:
        print('golden 文件     : %s' % golden_path)
    if actual_path is not None:
        print('待测文件        : %s' % actual_path)
    print('容差            : rtol=%g, atol=%g' % (rtol, atol))
    print('最大绝对误差    : %.6e' % stats['max_abs'])
    print('最大相对误差    : %.6e' % stats['max_rel'])
    if 'worst_golden' in stats:
        print('最大误差处      : golden=%.8g, actual=%.8g'
              % (stats['worst_golden'], stats['worst_actual']))
    print('超差元素个数    : %d' % stats['bad'])


def print_samples(x, golden, dtype):
    x64 = x.astype(np.float64).ravel()
    g64 = golden.astype(np.float64).ravel()
    count = min(SAMPLE_COUNT, x64.size)
    print('前 %d 个样例（x -> golden）：' % count)
    for index in range(count):
        print('  [%d] x=%+.6f -> golden=%+.8f' % (index, x64[index], g64[index]))


def describe(shape, dtype, x, golden):
    total = int(np.prod(shape))
    print('形状(N4 N3 N2 N1): %s' % (tuple(shape),))
    print('元素个数        : %d' % total)
    print('数据类型        : %s（每元素 %d 字节）' % (dtype.name, dtype.itemsize))


def do_gen_data(directory, shape, dtype):
    x, golden = make_data(shape, dtype)
    print('==== 生成 golden 数据 ====')
    describe(shape, dtype, x, golden)
    print_samples(x, golden, dtype)
    x_path = os.path.join(directory, 'input_x.bin')
    golden_path = os.path.join(directory, 'golden_y.bin')
    x_size = write_bin(x_path, x, dtype)
    golden_size = write_bin(golden_path, golden, dtype)
    print('输入文件        : %s (%d 字节)' % (os.path.abspath(x_path), x_size))
    print('golden 文件     : %s (%d 字节)' % (os.path.abspath(golden_path), golden_size))
    expected = int(np.prod(shape)) * dtype.itemsize
    if x_size != expected or golden_size != expected:
        sys.stderr.write('[FAIL] 落盘大小与元素个数不符，期望 %d 字节\n' % expected)
        return 1
    print('[PASS] golden 数据生成完成')
    return 0


def do_compare(golden_path, actual_path, dtype, rtol, atol):
    golden = read_bin(golden_path, dtype)
    actual = read_bin(actual_path, dtype)
    print('==== 精度对比 ====')
    if golden.size != actual.size:
        sys.stderr.write('[FAIL] 元素个数不一致：golden=%d, actual=%d\n'
                         % (golden.size, actual.size))
        return 2
    stats = evaluate(golden, actual, rtol, atol)
    report(stats, rtol, atol, golden_path, actual_path)
    if stats['bad'] != 0:
        print('[FAIL] 存在 %d 个超出容差的元素' % stats['bad'])
        return 1
    print('[PASS] 全部 %d 个元素在容差范围内' % stats['count'])
    return 0


def do_self_check(shape, dtype, rtol, atol):
    failures = []

    def check(condition, name, detail=''):
        suffix = (' :: %s' % detail) if detail else ''
        if condition:
            print('[PASS] %s%s' % (name, suffix))
        else:
            print('[FAIL] %s%s' % (name, suffix))
            failures.append(name)

    print('==== 工具自检（numpy 链路，无需设备）====')
    x, golden = make_data(shape, dtype)
    describe(shape, dtype, x, golden)
    print_samples(x, golden, dtype)

    check(x.size == int(np.prod(shape)), '生成数据元素个数与形状一致',
          'size=%d' % x.size)
    check(bool(np.all(np.isfinite(golden.astype(np.float64)))), 'golden 无 NaN/Inf')
    check(bool(np.all(np.abs(x.astype(np.float64)) < 1.0)), '输入全部落在 (-1, 1) 内')
    max_abs_input = float(np.max(np.abs(x.astype(np.float64)))) if x.size else 0.0
    check(max_abs_input <= 0.99 + 1e-3, '输入落在 (-0.99, 0.99) 均匀区间',
          'max|x|=%.6f' % max_abs_input)

    reference = np.arctanh(x.astype(np.float64))
    stats = evaluate(golden, reference, rtol, atol)
    check(stats['bad'] == 0, '量化后的 golden 与 float64 参考一致',
          'max_abs=%.6e, max_rel=%.6e, 超差=%d'
          % (stats['max_abs'], stats['max_rel'], stats['bad']))

    round_trip = from_bytes(to_bytes(golden, dtype), dtype)
    stats_round_trip = evaluate(golden, round_trip, rtol, atol)
    check(stats_round_trip['bad'] == 0 and stats_round_trip['max_abs'] == 0.0,
          'bin 序列化/反序列化链路无损', 'max_abs=%.6e' % stats_round_trip['max_abs'])

    perturbed = (golden.astype(np.float64) + 0.05).astype(dtype)
    stats_bad = evaluate(golden, perturbed, rtol, atol)
    check(stats_bad['bad'] > 0, '比较逻辑能识别超差数据',
          '超差元素=%d' % stats_bad['bad'])

    if failures:
        print('[FAIL] 自检失败 %d 项：%s' % (len(failures), ', '.join(failures)))
        return 1
    print('[PASS] 自检通过：生成 -> golden -> 落盘/读取 -> 比较 链路可用')
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description='atanh 算子离线精度校验工具（仅依赖 numpy）')
    parser.add_argument('--shape', nargs=4, type=int, default=[2, 3, 16, 32],
                        metavar=('N4', 'N3', 'N2', 'N1'),
                        help='输入形状 N4 N3 N2 N1，默认 2 3 16 32')
    parser.add_argument('--dtype', default='float16',
                        help='数据落盘类型，默认 float16（支持 float32）')
    parser.add_argument('--rtol', type=float, default=DEFAULT_RTOL,
                        help='相对容差，默认 %(default)g')
    parser.add_argument('--atol', type=float, default=DEFAULT_ATOL,
                        help='绝对容差，默认 %(default)g')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--gen-data', metavar='DIR',
                       help='在 DIR 下生成 input_x.bin 与 golden_y.bin')
    group.add_argument('--compare', nargs=2, metavar=('GOLDEN', 'OUT'),
                       help='比较 GOLDEN 与 OUT 两个二进制文件')
    group.add_argument('--self-check', action='store_true',
                       help='用 numpy 自身验证生成与比较链路')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    shape = tuple(int(dim) for dim in args.shape)
    for dim in shape:
        if dim <= 0:
            sys.stderr.write('[FAIL] --shape 的每一维必须是正整数，收到 %s\n' % (shape,))
            return 2
    dtype = resolve_dtype(args.dtype)
    rtol = float(args.rtol)
    atol = float(args.atol)
    if rtol < 0.0 or atol < 0.0:
        sys.stderr.write('[FAIL] --rtol/--atol 不能为负\n')
        return 2

    if args.gen_data is not None:
        return do_gen_data(args.gen_data, shape, dtype)
    if args.compare is not None:
        return do_compare(args.compare[0], args.compare[1], dtype, rtol, atol)
    return do_self_check(shape, dtype, rtol, atol)


if __name__ == '__main__':
    sys.exit(main())
