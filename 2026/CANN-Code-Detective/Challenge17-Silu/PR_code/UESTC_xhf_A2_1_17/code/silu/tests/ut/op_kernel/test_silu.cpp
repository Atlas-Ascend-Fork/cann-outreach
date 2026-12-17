/*!
 * \file test_silu.cpp
 * \brief Silu 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "silu_tiling.h"
#include "../../../op_kernel/silu.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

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
    constexpr uint32_t numBlocks = 32;
    constexpr size_t blockLength = size / numBlocks;

    constexpr size_t byteSize = size * sizeof(float);
    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);
    std::vector<uint8_t> xHost(byteSize);
    std::ifstream input(root + "/input/x.bin", std::ios::binary);
    ASSERT_TRUE(input.good());
    input.read(reinterpret_cast<char*>(xHost.data()), static_cast<std::streamsize>(byteSize));
    ASSERT_EQ(input.gcount(), static_cast<std::streamsize>(byteSize));

    const auto release = [](uint8_t* buffer) { AscendC::GmFree(buffer); };
    using GmBuffer = std::unique_ptr<uint8_t, decltype(release)>;
    const GmBuffer x(static_cast<uint8_t*>(AscendC::GmAlloc(byteSize)), release);
    ASSERT_NE(x.get(), nullptr);
    const GmBuffer y(static_cast<uint8_t*>(AscendC::GmAlloc(byteSize)), release);
    ASSERT_NE(y.get(), nullptr);
    const GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)), release);
    ASSERT_NE(workspace.get(), nullptr);
    const GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize)), release);
    ASSERT_NE(tiling.get(), nullptr);

    std::memcpy(x.get(), xHost.data(), byteSize);
    auto* tilingData = reinterpret_cast<SiluTilingData*>(tiling.get());
    tilingData->totalNum = size;
    tilingData->blockFactor = blockLength;
    tilingData->ubFactor = blockLength;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((silu<1>), numBlocks, x.get(), y.get(), workspace.get(), tiling.get());

    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.good());
    output.write(reinterpret_cast<const char*>(y.get()), static_cast<std::streamsize>(byteSize));
    ASSERT_TRUE(output.good());
}
