/*!
 * \file test_gelu.cpp
 * \brief Exercise both Gelu specializations with multiple cores and UB tiles.
 */
#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

namespace {
struct FreeGm {
    void operator()(uint8_t* p) const { AscendC::GmFree(p); }
};
using Buffer = std::unique_ptr<uint8_t, FreeGm>;

Buffer Allocate(size_t bytes)
{
    return Buffer(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)));
}

double Reference(double x)
{
    const double z = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(z));
}

TEST(GeluKernelTest, FloatSample)
{
    constexpr size_t count = 8 * 2048;
    constexpr size_t bytes = count * sizeof(float);
    constexpr uint32_t cores = 16;
    const char* directory = std::getenv("SAMPLE_DIR");
    ASSERT_NE(directory, nullptr);
    const std::string root(directory);
    auto x = Allocate(bytes);
    auto y = Allocate(bytes);
    auto workspace = Allocate(32);
    auto tiling = Allocate(sizeof(GeluTilingData));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);
    std::ifstream input(root + "/input/x.bin", std::ios::binary);
    ASSERT_TRUE(input.read(reinterpret_cast<char*>(x.get()), bytes));
    const GeluTilingData cfg{count, count / cores, 256};
    std::memcpy(tiling.get(), &cfg, sizeof(cfg));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(1);
    ICPU_RUN_KF((gelu<1>), cores, x.get(), y.get(), workspace.get(), tiling.get());
    const auto* src = reinterpret_cast<const float*>(x.get());
    const auto* dst = reinterpret_cast<const float*>(y.get());
    for (size_t i = 0; i < count; ++i) {
        ASSERT_NEAR(dst[i], Reference(src[i]), 1.e-4) << i;
    }
    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.write(reinterpret_cast<const char*>(y.get()), bytes));
}

TEST(GeluKernelTest, HalfTailWithGuard)
{
    constexpr size_t count = 1027;
    constexpr size_t padding = 16;
    constexpr size_t block = 576;
    constexpr uint32_t cores = (count + block - 1) / block;
    constexpr float sentinel = -32.0f;
    auto x = Allocate((count + padding) * sizeof(half));
    auto y = Allocate((count + padding) * sizeof(half));
    auto workspace = Allocate(32);
    auto tiling = Allocate(sizeof(GeluTilingData));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);
    auto* src = reinterpret_cast<half*>(x.get());
    auto* dst = reinterpret_cast<half*>(y.get());
    for (size_t i = 0; i < count + padding; ++i) {
        src[i] = static_cast<half>((static_cast<int>(i % 81) - 40) * 0.125f);
        dst[i] = static_cast<half>(sentinel);
    }
    const GeluTilingData cfg{count, block, 128};
    std::memcpy(tiling.get(), &cfg, sizeof(cfg));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF((gelu<0>), cores, x.get(), y.get(), workspace.get(), tiling.get());
    for (size_t i = 0; i < count; ++i) {
        ASSERT_NEAR(static_cast<float>(dst[i]), Reference(static_cast<float>(src[i])), 0.002) << i;
    }
    for (size_t i = count; i < count + padding; ++i) {
        ASSERT_EQ(static_cast<float>(dst[i]), sentinel) << i;
    }
}
} // namespace
