/*!
 * \file test_sqrt.cpp
 * \brief Sqrt 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 覆盖：固定形状快路径、通用路径、非 32 字节对齐尾块、多核切分、多分块循环、空张量。
 * 半精度数据以 uint16_t 位模式存放，仅按字节与 kernel 交互，不依赖 half 类型细节。
 */

#include "sqrt_tiling.h"
#include "../../../op_kernel/sqrt.cpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <type_traits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

namespace {

constexpr uint32_t FIXED_BLOCK = 8;
constexpr size_t FIXED_TOTAL = 16384;

// 与 sqrt_data/gen_data.py 中一致：0, 0.25, 0.5, ... 24.0 循环，全部是 float16 可精确表示的值。
inline float InputValue(size_t i)
{
    return 0.25f * static_cast<float>(i % 97);
}

static uint16_t FloatToHalfBits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    uint32_t halfMant = mant >> 13;
    const uint32_t rest = mant & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (halfMant & 1u) != 0u)) {
        ++halfMant;
        if (halfMant == 0x400u) {
            halfMant = 0;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | halfMant);
}

static float HalfBitsToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int32_t shift = 0;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                ++shift;
            }
            mant &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(127 - 15 - shift) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// 参考结果：float64 开方后转回输入 dtype（float32 直接取整，float16 按位存回）。
template <typename T>
T RefSqrt(float value)
{
    const float root = static_cast<float>(std::sqrt(static_cast<double>(value)));
    if constexpr (std::is_same_v<T, float>) {
        return root;
    } else {
        return FloatToHalfBits(root);
    }
}

template <typename T>
float AsFloat(T value)
{
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return HalfBitsToFloat(value);
    }
}

template <typename T>
T FromFloat(float value)
{
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else {
        return FloatToHalfBits(value);
    }
}

template <typename T>
std::vector<T> MakeInput(size_t count)
{
    std::vector<T> host(count);
    for (size_t i = 0; i < count; ++i) {
        host[i] = FromFloat<T>(InputValue(i));
    }
    return host;
}

SqrtTilingData MakeTiling(int64_t total, int64_t blockFactor, int64_t ubFactor)
{
    SqrtTilingData data;
    data.totalNum = total;
    data.blockFactor = blockFactor;
    data.ubFactor = ubFactor;
    return data;
}

// 按 tilingKey 选择模板实例；返回输出 GM 的原始字节。
template <typename T>
std::vector<uint8_t> RunKernel(uint32_t tilingKey, uint32_t numBlocks, const std::vector<T>& xHost,
    const SqrtTilingData& tilingData)
{
    const size_t bytes = xHost.size() * sizeof(T);
    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SqrtTilingData)));
    memcpy(x, xHost.data(), bytes);
    memset(y, 0, bytes);
    memcpy(tiling, &tilingData, sizeof(SqrtTilingData));

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if constexpr (std::is_same_v<T, float>) {
        if (tilingKey == 3) {
            ICPU_RUN_KF((sqrt<3>), numBlocks, x, y, workspace, tiling);
        } else {
            ICPU_RUN_KF((sqrt<1>), numBlocks, x, y, workspace, tiling);
        }
    } else {
        if (tilingKey == 2) {
            ICPU_RUN_KF((sqrt<2>), numBlocks, x, y, workspace, tiling);
        } else {
            ICPU_RUN_KF((sqrt<0>), numBlocks, x, y, workspace, tiling);
        }
    }

    std::vector<uint8_t> result(bytes);
    memcpy(result.data(), y, bytes);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    return result;
}

template <typename T>
std::vector<T> ReadOutput(const std::vector<uint8_t>& raw)
{
    std::vector<T> out(raw.size() / sizeof(T));
    memcpy(out.data(), raw.data(), raw.size());
    return out;
}

// 逐元素比对：fp32 用 1e-6 相对误差，fp16 用约 2 ulp（2^-9）相对误差。
template <typename T>
void ExpectClose(const std::vector<T>& out, const std::vector<T>& x, const char* caseName)
{
    const double tolerance = std::is_same_v<T, float> ? 1e-6 : 1.953125e-3;
    size_t mismatches = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const float expected = AsFloat<T>(RefSqrt<T>(AsFloat<T>(x[i])));
        const float actual = AsFloat<T>(out[i]);
        const double diff = std::fabs(static_cast<double>(actual) - static_cast<double>(expected));
        const double bound = tolerance * (std::fabs(static_cast<double>(expected)) + 1e-6);
        if (!(diff <= bound)) {
            if (mismatches < 5) {
                ADD_FAILURE() << caseName << " index " << i << ": actual " << actual
                              << " expected " << expected << " diff " << diff << " bound " << bound;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u) << caseName << " has " << mismatches << " mismatched elements";
}

void SaveBin(const char* name, const void* data, size_t bytes)
{
    std::ofstream ofs(name, std::ios::binary);
    ASSERT_TRUE(ofs.good()) << "cannot open " << name;
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

class SqrtKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SqrtKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SqrtKernelTest TearDown" << endl;
    }
};

// 题目固定形状：float32 (8, 2048) 走固定入口，结果同时写入 bin 供 compare_data.py 比对。
TEST_F(SqrtKernelTest, fixed_float32)
{
    auto x = MakeInput<float>(FIXED_TOTAL);
    const auto raw = RunKernel<float>(3, FIXED_BLOCK, x, MakeTiling(16384, 2048, 2048));
    const auto out = ReadOutput<float>(raw);
    ExpectClose<float>(out, x, "fixed_float32");
    SaveBin("float32_output_sqrt_0.bin", out.data(), out.size() * sizeof(float));
}

// 题目固定形状：float16 (8, 2048) 走固定入口。
TEST_F(SqrtKernelTest, fixed_float16)
{
    auto x = MakeInput<uint16_t>(FIXED_TOTAL);
    const auto raw = RunKernel<uint16_t>(2, FIXED_BLOCK, x, MakeTiling(16384, 2048, 2048));
    const auto out = ReadOutput<uint16_t>(raw);
    ExpectClose<uint16_t>(out, x, "fixed_float16");
    SaveBin("float16_output_sqrt_0.bin", out.data(), out.size() * sizeof(uint16_t));
}

// 固定入口与通用入口在同一数据上必须逐位一致。
TEST_F(SqrtKernelTest, fixed_equals_generic_float32)
{
    auto x = MakeInput<float>(FIXED_TOTAL);
    const auto tiling = MakeTiling(16384, 2048, 2048);
    const auto fixedRaw = RunKernel<float>(3, FIXED_BLOCK, x, tiling);
    const auto genericRaw = RunKernel<float>(1, FIXED_BLOCK, x, tiling);
    EXPECT_TRUE(fixedRaw == genericRaw) << "fixed path differs from generic path (float32)";
}

TEST_F(SqrtKernelTest, fixed_equals_generic_float16)
{
    auto x = MakeInput<uint16_t>(FIXED_TOTAL);
    const auto tiling = MakeTiling(16384, 2048, 2048);
    const auto fixedRaw = RunKernel<uint16_t>(2, FIXED_BLOCK, x, tiling);
    const auto genericRaw = RunKernel<uint16_t>(0, FIXED_BLOCK, x, tiling);
    EXPECT_TRUE(fixedRaw == genericRaw) << "fixed path differs from generic path (float16)";
}

// 非 32 字节对齐的尾块：float32 1001 个元素 = 4004 字节。
TEST_F(SqrtKernelTest, generic_tail_float32)
{
    auto x = MakeInput<float>(1001);
    const auto raw = RunKernel<float>(1, 1, x, MakeTiling(1001, 1001, 1001));
    ExpectClose<float>(ReadOutput<float>(raw), x, "generic_tail_float32");
}

// 非 32 字节对齐的尾块：float16 1001 个元素 = 2002 字节。
TEST_F(SqrtKernelTest, generic_tail_float16)
{
    auto x = MakeInput<uint16_t>(1001);
    const auto raw = RunKernel<uint16_t>(0, 1, x, MakeTiling(1001, 1001, 1001));
    ExpectClose<uint16_t>(ReadOutput<uint16_t>(raw), x, "generic_tail_float16");
}

// 单核多分块：5000 个元素按 1000 分块，最后一块 500。
TEST_F(SqrtKernelTest, generic_multi_chunk_float32)
{
    auto x = MakeInput<float>(5000);
    const auto raw = RunKernel<float>(1, 1, x, MakeTiling(5000, 5000, 1000));
    ExpectClose<float>(ReadOutput<float>(raw), x, "generic_multi_chunk_float32");
}

// 多核不均分：10000 个元素、8 核，每核 1256，最后一核只剩 1208，核内再分 1024+184。
TEST_F(SqrtKernelTest, generic_multi_core_float32)
{
    auto x = MakeInput<float>(10000);
    const auto raw = RunKernel<float>(1, FIXED_BLOCK, x, MakeTiling(10000, 1256, 1024));
    ExpectClose<float>(ReadOutput<float>(raw), x, "generic_multi_core_float32");
}

// 空张量：host 给出 totalNum=0，kernel 不应访问任何数据。
TEST_F(SqrtKernelTest, empty_tensor)
{
    std::vector<float> x(1, 1.0f);
    const auto raw = RunKernel<float>(1, 1, x, MakeTiling(0, 8, 8));
    const auto out = ReadOutput<float>(raw);
    EXPECT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 0.0f) << "empty input must not write output";
}

} // namespace
