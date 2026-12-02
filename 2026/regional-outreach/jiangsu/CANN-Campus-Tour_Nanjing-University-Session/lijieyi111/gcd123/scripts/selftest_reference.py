#!/usr/bin/env python3
"""Offline checks for the gcd123 reference model and float16 helpers."""

from __future__ import annotations

import math
from typing import Iterable, List

from gcd123_reference import (
    broadcast_shape,
    float_to_fp16_bits,
    fp16_bits_to_float,
    fp16_bits_to_integer,
    gcd_tensor_bits,
    gcd_tensors,
    integer_to_fp16_bits,
)


def assert_equal(actual: Iterable[float], expected: Iterable[float], label: str) -> None:
    actual_list = list(actual)
    expected_list = list(expected)
    if len(actual_list) != len(expected_list):
        raise AssertionError(f"{label}: length {len(actual_list)} != {len(expected_list)}")
    for index, (got, want) in enumerate(zip(actual_list, expected_list)):
        if float(got) != float(want):
            raise AssertionError(f"{label}[{index}]: got {got!r}, expected {want!r}")


def test_float16_helpers() -> None:
    assert float_to_fp16_bits(1.0) == 0x3C00
    assert float_to_fp16_bits(-2.0) == 0xC000
    assert float_to_fp16_bits(65504.0) == 0x7BFF
    assert fp16_bits_to_float(0x3C00) == 1.0
    assert fp16_bits_to_integer(0xC000) == 2
    assert fp16_bits_to_integer(0x0000) == 0
    assert fp16_bits_to_integer(0x8000) == 0
    assert fp16_bits_to_integer(0x3E00) == 1  # 1.5 -> 1
    assert fp16_bits_to_integer(0x3C00) == 1
    assert integer_to_fp16_bits(0) == 0x0000
    assert integer_to_fp16_bits(1) == 0x3C00
    assert integer_to_fp16_bits(1023) == 0x63FE
    assert integer_to_fp16_bits(2048) == 0x6800
    assert integer_to_fp16_bits(2049) == 0x6800  # round-to-nearest-even
    assert integer_to_fp16_bits(65504) == 0x7BFF


def test_shape_inference() -> None:
    assert broadcast_shape((2, 1, 3, 1), (1, 2, 1, 4)) == (2, 2, 3, 4)
    assert broadcast_shape((1, 1, 1, 1), (5, 4, 3, 2)) == (5, 4, 3, 2)
    assert broadcast_shape((4, 1, 2, 3), (4, 5, 2, 3)) == (4, 5, 2, 3)

    for left, right in [((2, 3, 1, 4), (2, 4, 1, 4)), ((2, 1, 1, 1), (1, 2, 2)), ((0, 1, 1, 1), (1, 1, 1, 1))]:
        try:
            broadcast_shape(left, right)
        except ValueError:
            pass
        else:
            raise AssertionError(f"broadcast_shape({left}, {right}) should fail")


def test_elementwise() -> None:
    shape = (1, 1, 1, 4)
    self_values = [12.0, 18.0, 0.0, 7.0]
    other_values = [8.0, 24.0, 0.0, 13.0]
    output_shape, output = gcd_tensors(self_values, shape, other_values, shape)
    assert output_shape == shape
    assert_equal(output, [4.0, 6.0, 0.0, 1.0], "elementwise")

    _, output_bits = gcd_tensor_bits(self_values, shape, other_values, shape)
    assert output_bits == [float_to_fp16_bits(value) for value in [4.0, 6.0, 0.0, 1.0]]


def test_broadcast() -> None:
    self_shape = (2, 1, 3, 1)
    other_shape = (1, 2, 1, 4)
    self_values = [6.0, 10.0, 14.0, 22.0, 26.0, 34.0]
    other_values = [3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0]

    output_shape, output = gcd_tensors(self_values, self_shape, other_values, other_shape)
    assert output_shape == (2, 2, 3, 4)

    expected: List[float] = []
    for outer in range(2):
        for middle in range(2):
            for row in range(3):
                for col in range(4):
                    lhs = self_values[outer * 3 + row]
                    rhs = other_values[middle * 4 + col]
                    expected.append(float(math.gcd(int(abs(lhs)), int(abs(rhs)))))
    assert_equal(output, expected, "broadcast")


def test_zero_negative_and_large_values() -> None:
    shape = (1, 1, 2, 3)
    self_values = [0.0, -0.0, 5.0, -7.0, 4096.0, 65504.0]
    other_values = [0.0, 3.0, 0.0, -14.0, 1024.0, 32752.0]
    output_shape, output = gcd_tensors(self_values, shape, other_values, shape)
    assert output_shape == shape
    expected = [0.0, 3.0, 5.0, 7.0, 1024.0, float(math.gcd(65504, 32752))]
    assert_equal(output, expected, "zero/negative/large")


def test_fractional_values_are_truncated() -> None:
    shape = (1, 1, 1, 4)
    self_values = [1.5, 2.5, 0.5, 3.75]
    other_values = [2.5, 2.5, 2.5, 2.5]
    _, output = gcd_tensors(self_values, shape, other_values, shape)
    assert_equal(output, [1.0, 2.0, 2.0, 1.0], "fractional truncation")


def test_singleton_output() -> None:
    output_shape, output = gcd_tensors([42.0], (1, 1, 1, 1), [30.0], (1, 1, 1, 1))
    assert output_shape == (1, 1, 1, 1)
    assert_equal(output, [6.0], "singleton")


def main() -> None:
    test_float16_helpers()
    test_shape_inference()
    test_elementwise()
    test_broadcast()
    test_zero_negative_and_large_values()
    test_fractional_values_are_truncated()
    test_singleton_output()
    print("PASS: gcd123 reference self-test (7 groups)")


if __name__ == "__main__":
    main()
