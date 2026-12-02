#include "abs_tiling.h"
#include "../../../op_kernel/abs.cpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

static void RunFloatCase(size_t size, int64_t blockFactor, int64_t ubFactor, bool saveOutput)
{
    const float values[] = {-8.0f, -1.5f, -0.0f, 0.0f, 2.5f,
        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    std::vector<float> input(size);
    std::vector<float> output(size, -7.0f);
    for (size_t i = 0; i < size; ++i) {
        input[i] = values[i % (sizeof(values) / sizeof(values[0]))];
    }
    const size_t bytes = size * sizeof(float);
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<AbsTilingData*>(AscendC::GmAlloc(sizeof(AbsTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(x, input.data(), bytes);
    std::memcpy(y, output.data(), bytes);
    tiling->totalNum = size;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    const uint32_t blocks = static_cast<uint32_t>((size + blockFactor - 1) / blockFactor);
    ICPU_RUN_KF((abs<1>), blocks, x, y, workspace, reinterpret_cast<uint8_t*>(tiling));
    std::memcpy(output.data(), y, bytes);
    for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(output[i], std::fabs(input[i])) << "index=" << i;
        EXPECT_FALSE(std::signbit(output[i])) << "index=" << i;
    }
    if (saveOutput) {
        std::ofstream file("float32_output_abs_0.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data()), bytes);
        EXPECT_TRUE(file.good());
    }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST(AbsKernelTest, float_multicore)
{
    RunFloatCase(16384, 256, 256, true);
}

TEST(AbsKernelTest, float_tail)
{
    RunFloatCase(1031, 264, 128, false);
}

TEST(AbsKernelTest, half_tail)
{
    constexpr size_t size = 257;
    constexpr int64_t blockFactor = 80;
    const uint16_t values[] = {0x8000, 0x0000, 0xbc00, 0x4000, 0xfbff, 0xfc00};
    auto* x = static_cast<uint16_t*>(AscendC::GmAlloc(size * sizeof(uint16_t)));
    auto* y = static_cast<uint16_t*>(AscendC::GmAlloc(size * sizeof(uint16_t)));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<AbsTilingData*>(AscendC::GmAlloc(sizeof(AbsTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    for (size_t i = 0; i < size; ++i) {
        x[i] = values[i % (sizeof(values) / sizeof(values[0]))];
        y[i] = 0xffff;
    }
    tiling->totalNum = size;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = 64;
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((abs<0>), 4, reinterpret_cast<uint8_t*>(x), reinterpret_cast<uint8_t*>(y),
        workspace, reinterpret_cast<uint8_t*>(tiling));
    for (size_t i = 0; i < size; ++i) {
        EXPECT_EQ(y[i], static_cast<uint16_t>(x[i] & 0x7fff)) << "index=" << i;
    }
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
