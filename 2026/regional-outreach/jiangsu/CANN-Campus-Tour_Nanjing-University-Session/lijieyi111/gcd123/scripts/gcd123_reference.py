"""Reference model for the gcd123 Ascend C operator.

The model deliberately follows the kernel's bit-level float16 handling:

* the sign is ignored (Gcd is defined on absolute values),
* the magnitude is truncated to an integer,
* subnormal values and non-finite values become zero,
* the integer result is rounded to float16 with round-to-nearest-even.

These rules matter only for inputs outside the intended domain (finite,
integer-valued float16 numbers); they make edge-case output deterministic.
"""

from __future__ import annotations

import math
import struct
from typing import List, Sequence, Tuple

RANK = 4
FP16_SIGNIFICAND_BITS = 10
FP16_EXPONENT_SHIFT = 10
FP16_EXPONENT_MASK = 0x7C00
FP16_FRACTION_MASK = 0x03FF
FP16_INFINITY = 0x7C00

Shape4 = Tuple[int, int, int, int]


def _shape4(shape: Sequence[int]) -> Shape4:
    if len(shape) != RANK:
        raise ValueError(f"expected rank 4, got {len(shape)}")
    dims = tuple(int(dim) for dim in shape)
    if any(dim <= 0 for dim in dims):
        raise ValueError(f"all dimensions must be positive, got {dims}")
    return dims  # type: ignore[return-value]


def _numel(shape: Sequence[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def broadcast_shape(lhs: Sequence[int], rhs: Sequence[int]) -> Shape4:
    """Return the rank-4 NumPy-style broadcast shape."""
    lhs4 = _shape4(lhs)
    rhs4 = _shape4(rhs)
    output: List[int] = []
    for left, right in zip(lhs4, rhs4):
        if left == right:
            output.append(left)
        elif left == 1:
            output.append(right)
        elif right == 1:
            output.append(left)
        else:
            raise ValueError(f"shapes {lhs4} and {rhs4} are not broadcast-compatible")
    return tuple(output)  # type: ignore[return-value]


def _contiguous_strides(shape: Sequence[int]) -> Shape4:
    strides = [1, 1, 1, 1]
    for index in range(RANK - 2, -1, -1):
        strides[index] = strides[index + 1] * int(shape[index + 1])
    return tuple(strides)  # type: ignore[return-value]


def _broadcast_strides(input_shape: Sequence[int], output_shape: Sequence[int]) -> Shape4:
    contiguous = _contiguous_strides(input_shape)
    strides = [0, 0, 0, 0]
    for index, (input_dim, output_dim) in enumerate(zip(input_shape, output_shape)):
        if input_dim == output_dim:
            strides[index] = contiguous[index]
        elif input_dim == 1:
            strides[index] = 0
        else:
            raise ValueError(f"shape {tuple(input_shape)} cannot broadcast to {tuple(output_shape)}")
    return tuple(strides)  # type: ignore[return-value]


def float_to_fp16_bits(value: float) -> int:
    """Round a Python float to binary16 and return its 16-bit encoding."""
    try:
        packed = struct.pack("<e", float(value))
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"value {value!r} is outside the float16 range") from exc
    return int(struct.unpack("<H", packed)[0])


def fp16_bits_to_float(bits: int) -> float:
    if not 0 <= int(bits) <= 0xFFFF:
        raise ValueError(f"invalid float16 bits: {bits!r}")
    return float(struct.unpack("<e", struct.pack("<H", int(bits)))[0])


def fp16_bits_to_integer(bits: int) -> int:
    """Kernel-compatible floor(abs(value)) for a float16 bit pattern."""
    bits = int(bits) & 0xFFFF
    exponent_field = (bits & FP16_EXPONENT_MASK) >> FP16_EXPONENT_SHIFT
    if exponent_field == 0 or exponent_field == 0x1F:
        return 0
    significand = 0x400 | (bits & FP16_FRACTION_MASK)
    exponent = exponent_field - 15
    if exponent >= FP16_SIGNIFICAND_BITS:
        return significand << (exponent - FP16_SIGNIFICAND_BITS)
    if exponent >= 0:
        return significand >> (FP16_SIGNIFICAND_BITS - exponent)
    return 0


def integer_to_fp16_bits(value: int) -> int:
    """Kernel-compatible non-negative integer -> binary16, RNE rounding."""
    value = int(value)
    if value < 0:
        raise ValueError(f"expected a non-negative integer, got {value}")
    if value == 0:
        return 0

    msb = value.bit_length() - 1
    exponent = msb + 15
    if msb <= FP16_SIGNIFICAND_BITS:
        significand = value << (FP16_SIGNIFICAND_BITS - msb)
    else:
        shift = msb - FP16_SIGNIFICAND_BITS
        significand = value >> shift
        remainder = value & ((1 << shift) - 1)
        halfway = 1 << (shift - 1)
        if remainder > halfway or (remainder == halfway and (significand & 1) != 0):
            significand += 1
        if significand == 0x800:
            significand >>= 1
            exponent += 1

    if exponent >= 0x1F:
        return FP16_INFINITY
    return ((exponent << FP16_EXPONENT_SHIFT) | (significand & FP16_FRACTION_MASK)) & 0xFFFF


def _values_as_bits(values: Sequence[float], expected_count: int, name: str) -> List[int]:
    values = list(values)
    if len(values) != expected_count:
        raise ValueError(f"{name} has {len(values)} values, expected {expected_count}")
    return [float_to_fp16_bits(value) for value in values]


def gcd_tensor_bits(
    self_values: Sequence[float],
    self_shape: Sequence[int],
    other_values: Sequence[float],
    other_shape: Sequence[int],
) -> Tuple[Shape4, List[int]]:
    """Compute output float16 bits for two broadcast rank-4 tensors."""
    self4 = _shape4(self_shape)
    other4 = _shape4(other_shape)
    output_shape = broadcast_shape(self4, other4)

    self_bits = _values_as_bits(self_values, _numel(self4), "self")
    other_bits = _values_as_bits(other_values, _numel(other4), "other")
    self_strides = _broadcast_strides(self4, output_shape)
    other_strides = _broadcast_strides(other4, output_shape)
    output_strides = _contiguous_strides(output_shape)

    output_bits: List[int] = []
    for linear in range(_numel(output_shape)):
        self_offset = 0
        other_offset = 0
        for dim in range(RANK):
            coordinate = (linear // output_strides[dim]) % output_shape[dim]
            self_offset += coordinate * self_strides[dim]
            other_offset += coordinate * other_strides[dim]

        lhs = fp16_bits_to_integer(self_bits[self_offset])
        rhs = fp16_bits_to_integer(other_bits[other_offset])
        output_bits.append(integer_to_fp16_bits(math.gcd(lhs, rhs)))

    return output_shape, output_bits


def gcd_tensors(
    self_values: Sequence[float],
    self_shape: Sequence[int],
    other_values: Sequence[float],
    other_shape: Sequence[int],
) -> Tuple[Shape4, List[float]]:
    """Convenience wrapper returning decoded float16 values."""
    output_shape, output_bits = gcd_tensor_bits(self_values, self_shape, other_values, other_shape)
    return output_shape, [fp16_bits_to_float(bits) for bits in output_bits]
