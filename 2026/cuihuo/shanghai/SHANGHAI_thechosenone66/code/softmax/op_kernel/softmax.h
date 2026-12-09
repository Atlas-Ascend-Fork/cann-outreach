/*!
 * \file softmax.h
 * \brief Stable Softmax reductions with FP32 intermediates.
 */
#ifndef SOFTMAX_H
#define SOFTMAX_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"

/*!
 * \file softmax_half_rounding.h
 * \brief Resolve FP16 subnormal rounding ties using fixed-point arithmetic.
 */
#ifndef SOFTMAX_HALF_ROUNDING_H
#define SOFTMAX_HALF_ROUNDING_H

#include "kernel_operator.h"

namespace NsSoftmax::Fp16Rounding {
constexpr uint64_t ONE = uint64_t{1} << 56;
constexpr uint64_t LN2 = 49946518145322874ULL;  // round(ln(2) * 2^56)
constexpr uint64_t LIMB_MASK = (uint64_t{1} << 28) - 1;
constexpr float HALF_UNIT = 0x1p-24f;
constexpr float HALF_UNIT_INVERSE = 0x1p24f;
constexpr float MAX_REFINED_UNITS = 128.0f;

// Use two 28-bit limbs to retain 56 fractional bits without a 128-bit multiply.
__aicore__ inline uint64_t Multiply(uint64_t x, uint64_t y)
{
    const auto xh = x >> 28;
    const auto yh = y >> 28;
    const auto xl = x & LIMB_MASK;
    const auto yl = y & LIMB_MASK;
    const auto cross = xh * yl + xl * yh + ((xl * yl) >> 28);
    return xh * yh + ((cross + (uint64_t{1} << 27)) >> 28);
}

template <unsigned N>
struct Factorial {
    static constexpr uint64_t value = N * Factorial<N - 1>::value;
};

template <>
struct Factorial<0> {
    static constexpr uint64_t value = 1;
};

template <unsigned Degree = 0>
__aicore__ inline uint64_t ExpNegativeRemainder(uint64_t remainder)
{
    constexpr auto factorial = Factorial<Degree>::value;
    constexpr auto coefficient = (ONE + factorial / 2) / factorial;
    if constexpr (Degree == 17) {
        return coefficient;
    } else {
        return coefficient - Multiply(remainder, ExpNegativeRemainder<Degree + 1>(remainder));
    }
}

// All finite FP16 values are exact multiples of 2^-24.
__aicore__ inline int64_t HalfUnits(uint16_t bits)
{
    const uint32_t exponent = (bits >> 10) & 31;
    const uint64_t fraction = bits & 1023;
    const auto magnitude = static_cast<int64_t>(exponent == 0 ? fraction : (1024 + fraction) << (exponent - 1));
    return (bits & 0x8000) == 0 ? magnitude : -magnitude;
}

__aicore__ inline uint64_t Exponential(uint16_t bits, int64_t maximum)
{
    if (bits == 0xfc00) {
        return 0;
    }
    const auto gap = maximum - HalfUnits(bits);
    if (gap >= (int64_t{40} << 24)) {
        return 0;
    }
    const auto argument = static_cast<uint64_t>(gap) << 32;
    const auto exponent = argument / LN2;
    const auto mantissa = ExpNegativeRemainder(argument - exponent * LN2);
    return exponent == 0 ? mantissa : (mantissa + (uint64_t{1} << (exponent - 1))) >> exponent;
}

__aicore__ inline int32_t SumShift(int64_t length)
{
    int32_t shift = 10;
    for (; length > (int64_t{1} << 17); length = 1 + (length - 1) / 2) {
        ++shift;
    }
    return shift;
}

__aicore__ inline uint64_t Denominator(AscendC::GlobalTensor<uint16_t>& input,
                                       int64_t base, int64_t stride, int64_t length,
                                       int64_t maximum, int32_t shift)
{
    const auto halfUlp = uint64_t{1} << (shift - 1);
    uint64_t sum = 0;
    for (int64_t row = 0; row < length; ++row) {
        sum += (Exponential(input.GetValue(base + row * stride), maximum) + halfUlp) >> shift;
    }
    return sum;
}

// Compare against (lower + 0.5) * 2^-24, including ties-to-even.
__aicore__ inline uint32_t Round(uint32_t lower, uint64_t numerator, uint64_t denominator, int32_t sumShift)
{
    const uint64_t odd = 2 * lower + 1;
    const int32_t shift = 25 - sumShift;
    if (shift <= 0) {
        if (denominator > (ONE >> (-shift)) / odd) {
            return lower;
        }
        const auto midpoint = (denominator * odd) << (-shift);
        return lower + (numerator > midpoint || (numerator == midpoint && (lower & 1)));
    }
    const auto mask = (uint64_t{1} << shift) - 1;
    const auto remainder = (denominator & mask) * odd;
    const auto midpoint = (denominator >> shift) * odd + (remainder >> shift);
    return lower + (numerator > midpoint || (numerator == midpoint && (remainder & mask) == 0 && (lower & 1)));
}
} // namespace NsSoftmax::Fp16Rounding
#endif


namespace NsSoftmax {
using namespace AscendC;

constexpr float POSITIVE_INFINITY = __builtin_inff();
constexpr float QUIET_NAN = __builtin_nanf("");
constexpr int32_t QUEUE_DEPTH = 1;

template <typename T, bool RefineHalf = false>
class Softmax {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData& tiling)
    {
        layout_ = tiling;
        if (layout_.workUnits == 0) {
            return;
        }

        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), layout_.totalElements);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), layout_.totalElements);
        const auto tile = static_cast<int32_t>(layout_.tileElements);
        pipe_.InitBuffer(input_, QUEUE_DEPTH, tile * sizeof(T));
        pipe_.InitBuffer(output_, QUEUE_DEPTH, tile * sizeof(T));
        if constexpr (sizeof(T) != sizeof(float)) {
            pipe_.InitBuffer(converted_, tile * sizeof(float));
        }
        pipe_.InitBuffer(max_, tile * sizeof(float));
        pipe_.InitBuffer(sum_, tile * sizeof(float));
        pipe_.InitBuffer(scratch_, tile * sizeof(float));
        pipe_.InitBuffer(mask_, (tile / 8 + SOFTMAX_DMA_BYTES - 1) / SOFTMAX_DMA_BYTES * SOFTMAX_DMA_BYTES);

        if constexpr (RefineHalf) {
            if (layout_.innerLength > 1) {
                pipe_.InitBuffer(correction_, tile * sizeof(float));
                pipe_.InitBuffer(nextSum_, tile * sizeof(float));
                pipe_.InitBuffer(roundedUnits_, tile * sizeof(float));
                pipe_.InitBuffer(preciseSums_, tile * sizeof(uint64_t));
                pipe_.InitBuffer(roundingMask_, (tile / 8 + SOFTMAX_DMA_BYTES - 1) / SOFTMAX_DMA_BYTES * SOFTMAX_DMA_BYTES);
                halfBits_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x), layout_.totalElements);
            }
        }
        if (layout_.innerLength == 1 && layout_.axisLength == 2) {
            pipe_.InitBuffer(partnerOffsets_, tile * sizeof(uint32_t));
            auto offsets = partnerOffsets_.Get<uint32_t>();
            for (int32_t i = 0; i < tile; ++i) {
                offsets.SetValue(i, static_cast<uint32_t>((i ^ 1) * sizeof(float)));
            }
            const auto event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(event);
            WaitFlag<HardEvent::S_V>(event);
        }
    }

    __aicore__ inline void Process()
    {
        if (layout_.workUnits == 0) {
            return;
        }
        const auto first = static_cast<int64_t>(GetBlockIdx()) * layout_.unitsPerCore;
        const auto end = first + Min(layout_.unitsPerCore, layout_.workUnits - first);
        if (layout_.innerLength == 1 && layout_.axisLength <= 2) {
            for (auto unit = first; unit < end; ++unit) {
                const int64_t offset = unit * layout_.tileElements;
                ProcessShortRows(offset, Count(layout_.totalElements - offset));
            }
            return;
        }

        const auto rowElements = layout_.axisLength * layout_.innerLength;
        const auto outer = layout_.totalElements / rowElements;
        if (layout_.innerLength > 1 && layout_.innerLength % (SOFTMAX_DMA_BYTES / sizeof(T)) == 0) {
            const auto tilesPerOuter = 1 + (layout_.innerLength - 1) / layout_.tileElements;
            for (auto unit = first; unit < end; ++unit) {
                const int64_t column = (unit % tilesPerOuter) * layout_.tileElements;
                const int64_t base = unit / tilesPerOuter * rowElements + column;
                ProcessColumns(base, Count(layout_.innerLength - column));
            }
            return;
        }

        for (auto unit = first; unit < end; ++unit) {
            const auto start = unit * layout_.outerPerUnit;
            const auto stop = start + Min(layout_.outerPerUnit, outer - start);
            for (auto row = start; row < stop; ++row) {
                const auto base = row * rowElements;
                if (layout_.innerLength == 1) {
                    ProcessRow(base);
                } else {
                    for (int64_t column = 0; column < layout_.innerLength; column += layout_.tileElements) {
                        ProcessColumns(base + column, Count(layout_.innerLength - column));
                    }
                }
            }
        }
    }

private:
    __aicore__ inline static int64_t Min(int64_t left, int64_t right)
    {
        return left < right ? left : right;
    }

    __aicore__ inline int32_t Count(int64_t remaining) const
    {
        return static_cast<int32_t>(Min(layout_.tileElements, remaining));
    }

    __aicore__ inline static int32_t CompareCount(int32_t count)
    {
        return (count + SOFTMAX_COMPARE_LANES - 1) / SOFTMAX_COMPARE_LANES * SOFTMAX_COMPARE_LANES;
    }

    __aicore__ inline LocalTensor<T> Load(int64_t offset, int32_t count)
    {
        auto tensor = input_.AllocTensor<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(tensor, x_[offset], copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
        input_.EnQue(tensor);
        return input_.DeQue<T>();
    }

    __aicore__ inline LocalTensor<float> AsFloat(LocalTensor<T>& tensor, int32_t count)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            return tensor.template ReinterpretCast<float>();
        } else {
            auto result = converted_.Get<float>();
            Cast(result, tensor, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            return result;
        }
    }

    __aicore__ inline void Store(int64_t offset, LocalTensor<float>& values, int32_t count)
    {
        auto tensor = output_.AllocTensor<T>();
        if constexpr (sizeof(T) == sizeof(float)) {
            Muls(tensor, values, 1.0f, count);
        } else {
            Cast(tensor, values, RoundMode::CAST_RINT, count);
        }
        output_.EnQue(tensor);
        tensor = output_.DeQue<T>();
        const DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(y_[offset], tensor, copy);
        output_.FreeTensor(tensor);
    }

    // Map input NaNs to +inf for the maximum pass. Both invalidate the whole
    // slice, and the maximum also detects the all-negative-infinity case.
    __aicore__ inline void MapNaNs(LocalTensor<float>& dest, LocalTensor<float>& src, int32_t count)
    {
        auto mask = mask_.Get<uint8_t>();
        Compare(mask, src, src, CMPMODE::EQ, CompareCount(count));
        PipeBarrier<PIPE_V>();
        Select(dest, mask, src, POSITIVE_INFINITY, SELMODE::VSEL_TENSOR_SCALAR_MODE, CompareCount(count));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadForMaximum(int64_t offset, LocalTensor<float>& dest, int32_t count)
    {
        auto input = Load(offset, count);
        auto values = AsFloat(input, count);
        MapNaNs(dest, values, count);
        input_.FreeTensor(input);
    }

    __aicore__ inline float ReadReduction(LocalTensor<float>& result)
    {
        const auto event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        return result.GetValue(0);
    }

    __aicore__ inline float TileMax(LocalTensor<float>& values, int32_t count)
    {
        auto result = max_.Get<float>();
        auto work = sum_.Get<float>();
        ReduceMax(result, values, work, count, false);
        return ReadReduction(result);
    }

    __aicore__ inline float TileSum(LocalTensor<float>& values, int32_t count)
    {
        auto result = max_.Get<float>();
        auto work = sum_.Get<float>();
        ReduceSum(result, values, work, count);
        return ReadReduction(result);
    }

    __aicore__ inline void Exponents(LocalTensor<float>& dest, int64_t offset, float maximum, int32_t count)
    {
        auto input = Load(offset, count);
        auto values = AsFloat(input, count);
        Adds(dest, values, -maximum, count);
        PipeBarrier<PIPE_V>();
        input_.FreeTensor(input);
        Exp(dest, dest, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessRow(int64_t base)
    {
        auto values = scratch_.Get<float>();
        const auto length = layout_.axisLength;
        float maximum = -POSITIVE_INFINITY;
        for (int64_t offset = 0; offset < length; offset += layout_.tileElements) {
            const auto count = Count(length - offset);
            LoadForMaximum(base + offset, values, count);
            const auto part = TileMax(values, count);
            maximum = part > maximum ? part : maximum;
            if (maximum == POSITIVE_INFINITY) {
                break;
            }
        }

        if (maximum == POSITIVE_INFINITY || maximum == -POSITIVE_INFINITY) {
            Duplicate(values, QUIET_NAN, Count(length));
            PipeBarrier<PIPE_V>();
            for (int64_t offset = 0; offset < length; offset += layout_.tileElements) {
                Store(base + offset, values, Count(length - offset));
            }
            return;
        }

        if (length <= layout_.tileElements) {
            const auto count = Count(length);
            // The maximum pass left the entire row in the scratch tile.
            Adds(values, values, -maximum, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            const float inverse = 1.0f / TileSum(values, count);
            Muls(values, values, inverse, count);
            PipeBarrier<PIPE_V>();
            Store(base, values, count);
            return;
        }

        float denominator = 0.0f;
        for (int64_t offset = 0; offset < length; offset += layout_.tileElements) {
            const auto count = Count(length - offset);
            Exponents(values, base + offset, maximum, count);
            denominator += TileSum(values, count);
        }
        const float inverse = 1.0f / denominator;
        for (int64_t offset = 0; offset < length; offset += layout_.tileElements) {
            const auto count = Count(length - offset);
            Exponents(values, base + offset, maximum, count);
            Muls(values, values, inverse, count);
            PipeBarrier<PIPE_V>();
            Store(base + offset, values, count);
        }
    }

    __aicore__ inline void FiniteMask(LocalTensor<float>& maximum, LocalTensor<float>& work, int32_t count)
    {
        auto mask = mask_.Get<uint8_t>();
        Abs(work, maximum, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, work, POSITIVE_INFINITY, CMPMODE::LT, CompareCount(count));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ColumnExponents(LocalTensor<float>& dest, int64_t offset,
                                           LocalTensor<float>& maximum, int32_t count)
    {
        auto input = Load(offset, count);
        auto values = AsFloat(input, count);
        Sub(dest, values, maximum, count);
        PipeBarrier<PIPE_V>();
        input_.FreeTensor(input);
        Exp(dest, dest, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RefineSubnormals(int64_t base, int64_t offset, LocalTensor<float>& values,
                                          LocalTensor<float>& maximum, LocalTensor<float>& work, int32_t count)
    {
        using namespace Fp16Rounding;
        auto scaled = correction_.Get<float>();
        auto units = roundedUnits_.Get<float>();
        auto mask = roundingMask_.Get<uint8_t>();
        auto words = mask.ReinterpretCast<uint32_t>();

        // Screen for probabilities near a midpoint in the FP16 subnormal lattice.
        Muls(scaled, values, HALF_UNIT_INVERSE, count);
        PipeBarrier<PIPE_V>();
        Mins(scaled, scaled, MAX_REFINED_UNITS, count);
        PipeBarrier<PIPE_V>();
        auto integers = work.ReinterpretCast<int32_t>();
        Cast(integers, scaled, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
        Cast(units, integers, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        Sub(work, scaled, units, count);
        PipeBarrier<PIPE_V>();
        Adds(work, work, -0.5f, count);
        PipeBarrier<PIPE_V>();
        Abs(work, work, count);
        Muls(units, scaled, 0x1p-19f, count);
        PipeBarrier<PIPE_V>();
        Sub(work, work, units, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, work, 0.0f, CMPMODE::LT, CompareCount(count));

        const auto readEvent = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readEvent);
        WaitFlag<HardEvent::V_S>(readEvent);
        const auto sumShift = SumShift(layout_.axisLength);
        auto sums = preciseSums_.Get<uint64_t>();
        for (int32_t word = 0; word * 32 < count; ++word) {
            auto candidates = words.GetValue(word);
            for (int32_t lane = word * 32; candidates != 0 && lane < count; ++lane, candidates >>= 1) {
                if ((candidates & 1) == 0) {
                    continue;
                }
                const auto q = scaled.GetValue(lane);
                if (!(q > 0.0f && q < MAX_REFINED_UNITS)) {
                    continue;
                }
                const auto lower = static_cast<int32_t>(q);
                const auto maxUnits = static_cast<int64_t>(maximum.GetValue(lane) * HALF_UNIT_INVERSE);
                auto sum = sums.GetValue(lane);
                if (sum == 0) {
                    sum = Denominator(halfBits_, base + lane, layout_.innerLength,
                                      layout_.axisLength, maxUnits, sumShift);
                    sums.SetValue(lane, sum);
                }
                const auto numerator = Exponential(halfBits_.GetValue(offset + lane), maxUnits);
                const auto rounded = static_cast<int32_t>(Round(lower, numerator, sum, sumShift));
                values.SetValue(lane, static_cast<float>(rounded) * HALF_UNIT);
            }
        }
        const auto writeEvent = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeEvent);
        WaitFlag<HardEvent::S_V>(writeEvent);
    }

    __aicore__ inline void ProcessColumns(int64_t base, int32_t count)
    {
        auto maximum = max_.Get<float>();
        auto denominator = sum_.Get<float>();
        auto values = scratch_.Get<float>();
        const auto stride = layout_.innerLength;

        Duplicate(maximum, -POSITIVE_INFINITY, count);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 0; row < layout_.axisLength; ++row) {
            LoadForMaximum(base + row * stride, values, count);
            Max(maximum, maximum, values, count);
            PipeBarrier<PIPE_V>();
        }

        Duplicate(denominator, 0.0f, count);
        PipeBarrier<PIPE_V>();
        if constexpr (RefineHalf) {
            auto correction = correction_.Get<float>();
            auto next = nextSum_.Get<float>();
            Duplicate(correction, 0.0f, count);
            PipeBarrier<PIPE_V>();
            // Compensated accumulation limits drift as an FP16 subnormal's
            // rounding boundary can be much finer than the usual relative tolerance.
            for (int64_t row = 0; row < layout_.axisLength; ++row) {
                ColumnExponents(values, base + row * stride, maximum, count);
                Sub(values, values, correction, count);
                PipeBarrier<PIPE_V>();
                Add(next, denominator, values, count);
                PipeBarrier<PIPE_V>();
                Sub(correction, next, denominator, count);
                PipeBarrier<PIPE_V>();
                Sub(correction, correction, values, count);
                PipeBarrier<PIPE_V>();
                const auto previous = denominator;
                denominator = next;
                next = previous;
            }
        } else {
            for (int64_t row = 0; row < layout_.axisLength; ++row) {
                ColumnExponents(values, base + row * stride, maximum, count);
                Add(denominator, denominator, values, count);
                PipeBarrier<PIPE_V>();
            }
        }

        if constexpr (RefineHalf) {
            auto sums = preciseSums_.Get<int32_t>();
            Duplicate(sums, 0, count * 2);
            PipeBarrier<PIPE_V>();
        }
        FiniteMask(maximum, values, count);
        auto mask = mask_.Get<uint8_t>();
        for (int64_t row = 0; row < layout_.axisLength; ++row) {
            const auto offset = base + row * stride;
            ColumnExponents(values, offset, maximum, count);
            Div(values, values, denominator, count);
            PipeBarrier<PIPE_V>();
            Select(values, mask, values, QUIET_NAN, SELMODE::VSEL_TENSOR_SCALAR_MODE, CompareCount(count));
            PipeBarrier<PIPE_V>();
            if constexpr (RefineHalf) {
                auto work = layout_.axisLength % 2 == 0 ? nextSum_.Get<float>() : sum_.Get<float>();
                RefineSubnormals(base, offset, values, maximum, work, count);
            }
            Store(offset, values, count);
        }
    }

    __aicore__ inline void ProcessShortRows(int64_t offset, int32_t count)
    {
        auto values = scratch_.Get<float>();
        auto maximum = max_.Get<float>();
        auto partner = sum_.Get<float>();
        LoadForMaximum(offset, values, count);
        auto mask = mask_.Get<uint8_t>();

        if (layout_.axisLength == 1) {
            FiniteMask(values, maximum, count);
            Duplicate(values, 1.0f, count);
        } else {
            Gather(partner, values, partnerOffsets_.Get<uint32_t>(), 0, count);
            PipeBarrier<PIPE_V>();
            Max(maximum, values, partner, count);
            PipeBarrier<PIPE_V>();
            Sub(values, values, maximum, count);
            Sub(partner, partner, maximum, count);
            PipeBarrier<PIPE_V>();
            Exp(values, values, count);
            Exp(partner, partner, count);
            PipeBarrier<PIPE_V>();
            Add(partner, values, partner, count);
            PipeBarrier<PIPE_V>();
            Div(values, values, partner, count);
            PipeBarrier<PIPE_V>();
            FiniteMask(maximum, partner, count);
        }
        PipeBarrier<PIPE_V>();
        Select(values, mask, values, QUIET_NAN, SELMODE::VSEL_TENSOR_SCALAR_MODE, CompareCount(count));
        PipeBarrier<PIPE_V>();
        Store(offset, values, count);
    }

    SoftmaxTilingData layout_{};
    TPipe pipe_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> input_;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> output_;
    TBuf<TPosition::VECCALC> converted_;
    TBuf<TPosition::VECCALC> max_;
    TBuf<TPosition::VECCALC> sum_;
    TBuf<TPosition::VECCALC> scratch_;
    TBuf<TPosition::VECCALC> mask_;
    TBuf<TPosition::VECCALC> partnerOffsets_;
    TBuf<TPosition::VECCALC> correction_;
    TBuf<TPosition::VECCALC> nextSum_;
    TBuf<TPosition::VECCALC> roundedUnits_;
    TBuf<TPosition::VECCALC> preciseSums_;
    TBuf<TPosition::VECCALC> roundingMask_;
    GlobalTensor<uint16_t> halfBits_;
    GlobalTensor<T> x_;
    GlobalTensor<T> y_;
};
} // namespace NsSoftmax
#endif
