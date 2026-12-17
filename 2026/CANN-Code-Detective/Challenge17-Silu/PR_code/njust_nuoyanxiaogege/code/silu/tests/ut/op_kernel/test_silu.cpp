/*!
 * \file test_silu.cpp
 * \brief Silu 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "silu_tiling.h"
#include "../../../op_kernel/silu.cpp"

#include <cmath>
#include <memory>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class SiluKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SiluKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SiluKernelTest TearDown" << endl;
    }
};

TEST_F(SiluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(SiluTilingData);
    constexpr uint32_t numBlocks = 8;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<float> xHost(size);
    std::vector<float> yHost(size);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    const auto gmFree = [](uint8_t* p) { AscendC::GmFree(p); };
    const auto allocate = [gmFree](size_t bytes) {
        return std::unique_ptr<uint8_t, decltype(gmFree)>(
            static_cast<uint8_t*>(AscendC::GmAlloc(bytes)), gmFree);
    };
    const auto x = allocate(xByteSize);
    const auto y = allocate(yByteSize);
    const auto workspace = allocate(32);
    const auto tiling = allocate(tilingDataSize);
    ASSERT_NE(x.get(), nullptr);
    ASSERT_NE(y.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    std::ifstream input(root + "/input/x.bin", std::ios::binary);
    ASSERT_TRUE(input.good());
    input.read(reinterpret_cast<char*>(xHost.data()), xByteSize);
    ASSERT_EQ(input.gcount(), static_cast<std::streamsize>(xByteSize));
    std::memcpy(x.get(), xHost.data(), xByteSize);

    const SiluTilingData data{size, size / numBlocks, size / numBlocks / 8};
    std::memcpy(tiling.get(), &data, tilingDataSize);
    ICPU_SET_TILING_KEY(SILU_TPL_SCH_MODE_1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((silu<SILU_TPL_SCH_MODE_1>), numBlocks, x.get(), y.get(), workspace.get(), tiling.get());

    std::memcpy(yHost.data(), y.get(), yByteSize);
    for (size_t i = 0; i < size; ++i) {
        const double v = xHost[i];
        EXPECT_NEAR(yHost[i], v / (1.0 + std::exp(-v)), 1e-5) << "index=" << i;
    }

    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.good());
    output.write(reinterpret_cast<const char*>(yHost.data()), yByteSize);
    ASSERT_TRUE(output.good());
}
