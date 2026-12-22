/*!
 * \file test_gelu.cpp
 * \brief Verify the FP32 sample using the same block and tile sizes as the host.
 */
#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {
struct GmDeleter {
    void operator()(uint8_t* data) const
    {
        AscendC::GmFree(data);
    }
};

using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocateGm(size_t bytes)
{
    return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
}

TEST(GeluKernelTest, test_kernel_run)
{
    constexpr int64_t total = 8 * 2048;
    constexpr int64_t perCore = 1024;
    constexpr int64_t perTile = 512;
    constexpr uint32_t numBlocks = total / perCore;
    constexpr size_t bytes = total * sizeof(float);
    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);

    auto x = AllocateGm(bytes);
    auto y = AllocateGm(bytes);
    auto workspace = AllocateGm(32);
    auto tiling = AllocateGm(sizeof(GeluTilingData));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);
    std::ifstream input(root + "/input/x.bin", std::ios::binary);
    ASSERT_TRUE(input.read(reinterpret_cast<char*>(x.get()), bytes));
    const GeluTilingData data{total, perCore, perTile};
    std::memcpy(tiling.get(), &data, sizeof(data));

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((gelu<1>), numBlocks, x.get(), y.get(), workspace.get(), tiling.get());

    const auto* values = reinterpret_cast<const float*>(x.get());
    const auto* actual = reinterpret_cast<const float*>(y.get());
    for (int64_t i = 0; i < total; ++i) {
        const double v = values[i];
        const double arg = 0.7978845608028654 * (v + 0.044715 * v * v * v);
        const double expected = 0.5 * v * (1.0 + std::tanh(arg));
        ASSERT_NEAR(actual[i], expected, 1e-4 + 1e-4 * std::abs(expected)) << "index " << i;
    }
    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(y.get()), bytes));
    output.close();
    ASSERT_FALSE(output.fail());
}
} // namespace
