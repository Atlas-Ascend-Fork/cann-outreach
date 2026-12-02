#include "leakyrelu_tiling.h"
#include "../../../op_kernel/leakyrelu.cpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace {
struct GmDeleter {
    void operator()(uint8_t* ptr) const { if (ptr) AscendC::GmFree(ptr); }
};
using GmPtr = std::unique_ptr<uint8_t, GmDeleter>;
template <typename T, uint32_t Mode>
void RunCase(size_t count, int64_t block, int64_t tile, float slope)
{
    constexpr size_t guard = 64;
    const size_t bytes = count * sizeof(T);
    GmPtr x(static_cast<uint8_t*>(AscendC::GmAlloc(bytes + guard)));
    GmPtr y(static_cast<uint8_t*>(AscendC::GmAlloc(bytes + guard)));
    GmPtr workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmPtr tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LeakyreluTilingData))));
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);
    std::memset(y.get(), 0xa5, bytes + guard);
    auto* input = reinterpret_cast<T*>(x.get());
    for (size_t i = 0; i < count; ++i) input[i] = static_cast<T>((static_cast<int>(i % 127) - 63) / 7.0f);
    LeakyreluTilingData data{};
    data.totalNum = count;
    data.blockFactor = block;
    data.ubFactor = tile;
    data.negativeSlope = slope;
    std::memcpy(tiling.get(), &data, sizeof(data));
    const uint32_t blocks = count == 0 ? 1 : (count / block + (count % block != 0));
    ICPU_SET_TILING_KEY(Mode);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((leakyrelu<Mode>), blocks, x.get(), y.get(), workspace.get(), tiling.get());
    const auto* output = reinterpret_cast<const T*>(y.get());
    for (size_t i = 0; i < count; ++i) {
        const float value = static_cast<float>(input[i]);
        const T expected = static_cast<T>(value > 0.0f ? value : slope * value);
        const float reference = static_cast<float>(expected);
        ASSERT_NEAR(static_cast<float>(output[i]), reference, 1e-4f + 1e-4f * std::abs(reference)) << "index=" << i;
    }
    for (size_t i = bytes; i < bytes + guard; ++i) EXPECT_EQ(y.get()[i], 0xa5) << "guard=" << i;
}
TEST(LeakyreluKernel, OfficialFloat32) { RunCase<float,1>(16384,1024,1024,.01f); }
TEST(LeakyreluKernel, OfficialFloat16) { RunCase<half,0>(16384,1024,1024,.01f); }
TEST(LeakyreluKernel, FloatTail) { RunCase<float,1>(1001,1008,256,.01f); }
TEST(LeakyreluKernel, HalfTail) { RunCase<half,0>(1001,1008,256,.01f); }
TEST(LeakyreluKernel, TailCore) { RunCase<float,1>(32769,1000,256,.125f); }
TEST(LeakyreluKernel, MultipleTiles) { RunCase<half,0>(100000,50000,4096,.01f); }
TEST(LeakyreluKernel, ZeroSlope) { RunCase<float,1>(1001,1008,256,0.f); }
TEST(LeakyreluKernel, NegativeSlope) { RunCase<half,0>(1001,1008,256,-.5f); }
TEST(LeakyreluKernel, SingleElement) { RunCase<half,0>(1,16,16,.01f); }
TEST(LeakyreluKernel, Empty) { RunCase<float,1>(0,0,0,.01f); }
}
