/*!
 * \file test_clip_by_value.cpp
 * \brief ClipByValue 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "clip_by_value_tiling.h"
#include "../../../op_kernel/clip_by_value.cpp"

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

TEST(ClipByValueKernelTest, test_kernel_run)
{
    constexpr size_t count = 16384;
    constexpr size_t bytes = count * sizeof(float);
    constexpr uint32_t blocks = 1;
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    auto xOwner = AllocateGm(bytes);
    ASSERT_NE(xOwner.get(), nullptr) << "GM allocation failed: x";
    auto* x = xOwner.get();
    auto clip_value_minOwner = AllocateGm(bytes);
    ASSERT_NE(clip_value_minOwner.get(), nullptr) << "GM allocation failed: clip_value_min";
    auto* clip_value_min = clip_value_minOwner.get();
    auto clip_value_maxOwner = AllocateGm(bytes);
    ASSERT_NE(clip_value_maxOwner.get(), nullptr) << "GM allocation failed: clip_value_max";
    auto* clip_value_max = clip_value_maxOwner.get();
    auto yOwner = AllocateGm(bytes + 32);
    ASSERT_NE(yOwner.get(), nullptr) << "GM allocation failed: y";
    auto* y = yOwner.get();
    auto workspaceOwner = AllocateGm(32);
    ASSERT_NE(workspaceOwner.get(), nullptr) << "GM allocation failed: workspace";
    auto* workspace = workspaceOwner.get();
    auto tilingOwner = AllocateGm(sizeof(ClipByValueTilingData));
    ASSERT_NE(tilingOwner.get(), nullptr) << "GM allocation failed: tiling";
    auto* tiling = tilingOwner.get();
    ASSERT_NO_FATAL_FAILURE(ReadInput(root + "/input/x.bin", x, bytes));
    ASSERT_NO_FATAL_FAILURE(ReadInput(root + "/input/clip_value_min.bin", clip_value_min, bytes));
    ASSERT_NO_FATAL_FAILURE(ReadInput(root + "/input/clip_value_max.bin", clip_value_max, bytes));
    std::memset(y, 0xA5, bytes + 32);
    const ClipByValueTilingData data{count, 16384, 512};
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((clip_by_value<1>), blocks, x, clip_value_min, clip_value_max, y, workspace, tiling);
    for (size_t i = bytes; i < bytes + 32; ++i) {
        ASSERT_EQ(y[i], 0xA5) << i;
    }
    std::ofstream file(root + "/output/y.bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(y), bytes);
    file.close();
    ASSERT_TRUE(file.good());
}

TEST(ClipByValueKernelTest, unaligned_last_core_preserves_guard)
{
    constexpr size_t count = 1025;
    constexpr size_t bytes = count * sizeof(float);
    constexpr uint32_t blocks = 2;
    auto xOwner = AllocateGm(bytes);
    ASSERT_NE(xOwner.get(), nullptr) << "GM allocation failed: x";
    auto* x = xOwner.get();
    auto clip_value_minOwner = AllocateGm(bytes);
    ASSERT_NE(clip_value_minOwner.get(), nullptr) << "GM allocation failed: clip_value_min";
    auto* clip_value_min = clip_value_minOwner.get();
    auto clip_value_maxOwner = AllocateGm(bytes);
    ASSERT_NE(clip_value_maxOwner.get(), nullptr) << "GM allocation failed: clip_value_max";
    auto* clip_value_max = clip_value_maxOwner.get();
    auto yOwner = AllocateGm(bytes + 32);
    ASSERT_NE(yOwner.get(), nullptr) << "GM allocation failed: y";
    auto* y = yOwner.get();
    auto workspaceOwner = AllocateGm(32);
    ASSERT_NE(workspaceOwner.get(), nullptr) << "GM allocation failed: workspace";
    auto* workspace = workspaceOwner.get();
    auto tilingOwner = AllocateGm(sizeof(ClipByValueTilingData));
    ASSERT_NE(tilingOwner.get(), nullptr) << "GM allocation failed: tiling";
    auto* tiling = tilingOwner.get();
    auto* values = reinterpret_cast<float*>(x);
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 2.0f;
    }
    std::fill_n(reinterpret_cast<float*>(clip_value_min), count, -1.0f);
    std::fill_n(reinterpret_cast<float*>(clip_value_max), count, 2.0f);
    std::memset(y, 0xA5, bytes + 32);
    const ClipByValueTilingData data{count, 520, 512};
    std::memcpy(tiling, &data, sizeof(data));
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((clip_by_value<1>), blocks, x, clip_value_min, clip_value_max, y, workspace, tiling);
    for (size_t i = bytes; i < bytes + 32; ++i) {
        ASSERT_EQ(y[i], 0xA5) << i;
    }
    const auto* actual = reinterpret_cast<const float*>(y);
    for (size_t i = 0; i < count; ++i) {
        ASSERT_EQ(actual[i], std::clamp(values[i], -1.0f, 2.0f)) << i;
    }
}
