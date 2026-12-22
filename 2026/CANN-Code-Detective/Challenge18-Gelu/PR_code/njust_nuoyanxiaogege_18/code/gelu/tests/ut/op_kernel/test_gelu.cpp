/*!
 * \file test_gelu.cpp
 * \brief Gelu 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>

namespace {
auto AllocateGm(size_t bytes)
{
    auto release = [](uint8_t* p) { AscendC::GmFree(p); };
    return std::unique_ptr<uint8_t, decltype(release)>(
        static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), release);
}

void ReadInput(const std::string& path, uint8_t* dst, size_t bytes)
{
    std::ifstream file(path, std::ios::binary);
    ASSERT_TRUE(file.good()) << path;
    file.read(reinterpret_cast<char*>(dst), bytes);
    ASSERT_EQ(file.gcount(), static_cast<std::streamsize>(bytes)) << path;
}
}

TEST(GeluKernelTest, test_kernel_run)
{
    constexpr size_t count = 16384;
    constexpr size_t bytes = count * sizeof(float);
    constexpr uint32_t blocks = 8;
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    auto xOwner = AllocateGm(bytes);
    ASSERT_NE(xOwner.get(), nullptr) << "GM allocation failed: x";
    auto* x = xOwner.get();
    auto yOwner = AllocateGm(bytes + 32);
    ASSERT_NE(yOwner.get(), nullptr) << "GM allocation failed: y";
    auto* y = yOwner.get();
    auto workspaceOwner = AllocateGm(32);
    ASSERT_NE(workspaceOwner.get(), nullptr) << "GM allocation failed: workspace";
    auto* workspace = workspaceOwner.get();
    auto tilingOwner = AllocateGm(sizeof(GeluTilingData));
    ASSERT_NE(tilingOwner.get(), nullptr) << "GM allocation failed: tiling";
    auto* tiling = tilingOwner.get();
    ASSERT_NO_FATAL_FAILURE(ReadInput(root + "/input/x.bin", x, bytes));
    std::memset(y, 0xA5, bytes + 32);
    const GeluTilingData data{count, 2048, 256};
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((gelu<1>), blocks, x, y, workspace, tiling);
    for (size_t i = bytes; i < bytes + 32; ++i) {
        ASSERT_EQ(y[i], 0xA5) << i;
    }
    std::ofstream file(root + "/output/y.bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(y), bytes);
    file.close();
    ASSERT_TRUE(file.good());
}

TEST(GeluKernelTest, unaligned_last_core_preserves_guard)
{
    constexpr size_t count = 2049;
    constexpr size_t bytes = count * sizeof(float);
    constexpr uint32_t blocks = 5;
    auto xOwner = AllocateGm(bytes);
    ASSERT_NE(xOwner.get(), nullptr) << "GM allocation failed: x";
    auto* x = xOwner.get();
    auto yOwner = AllocateGm(bytes + 32);
    ASSERT_NE(yOwner.get(), nullptr) << "GM allocation failed: y";
    auto* y = yOwner.get();
    auto workspaceOwner = AllocateGm(32);
    ASSERT_NE(workspaceOwner.get(), nullptr) << "GM allocation failed: workspace";
    auto* workspace = workspaceOwner.get();
    auto tilingOwner = AllocateGm(sizeof(GeluTilingData));
    ASSERT_NE(tilingOwner.get(), nullptr) << "GM allocation failed: tiling";
    auto* tiling = tilingOwner.get();
    auto* values = reinterpret_cast<float*>(x);
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 2.0f;
    }
    std::memset(y, 0xA5, bytes + 32);
    const GeluTilingData data{count, 512, 256};
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((gelu<1>), blocks, x, y, workspace, tiling);
    for (size_t i = bytes; i < bytes + 32; ++i) {
        ASSERT_EQ(y[i], 0xA5) << i;
    }
    const auto* actual = reinterpret_cast<const float*>(y);
    for (size_t i = 0; i < count; ++i) {
        const double v = values[i];
        const double ref = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        ASSERT_NEAR(actual[i], ref, 1e-5) << i;
    }
}
