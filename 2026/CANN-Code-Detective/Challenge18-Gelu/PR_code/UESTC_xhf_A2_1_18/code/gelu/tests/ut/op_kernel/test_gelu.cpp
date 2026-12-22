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
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class GeluKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "GeluKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "GeluKernelTest TearDown" << endl;
    }
};

TEST_F(GeluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(GeluTilingData);
    constexpr uint32_t numBlocks = 32;
    constexpr size_t blockLength = size / numBlocks;
    constexpr size_t byteSize = size * sizeof(float);

    const char* sampleDir = std::getenv("SAMPLE_DIR");
    ASSERT_NE(sampleDir, nullptr);
    const std::string root(sampleDir);
    std::vector<uint8_t> inputHost(byteSize);
    std::ifstream input(root + "/input/x.bin", std::ios::binary);
    ASSERT_TRUE(input.good());
    input.read(reinterpret_cast<char*>(inputHost.data()), static_cast<std::streamsize>(byteSize));
    ASSERT_EQ(input.gcount(), static_cast<std::streamsize>(byteSize));

    const auto release = [](uint8_t* ptr) { AscendC::GmFree(ptr); };
    using Buffer = std::unique_ptr<uint8_t, decltype(release)>;
    const Buffer x(static_cast<uint8_t*>(AscendC::GmAlloc(byteSize)), release);
    ASSERT_NE(x.get(), nullptr);
    const Buffer y(static_cast<uint8_t*>(AscendC::GmAlloc(byteSize)), release);
    ASSERT_NE(y.get(), nullptr);
    const Buffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)), release);
    ASSERT_NE(workspace.get(), nullptr);
    const Buffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize)), release);
    ASSERT_NE(tiling.get(), nullptr);

    std::memcpy(x.get(), inputHost.data(), byteSize);
    auto* tilingData = reinterpret_cast<GeluTilingData*>(tiling.get());
    tilingData->totalNum = size;
    tilingData->blockFactor = blockLength;
    tilingData->ubFactor = blockLength;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((gelu<1>), numBlocks, x.get(), y.get(), workspace.get(), tiling.get());

    std::ofstream output(root + "/output/y.bin", std::ios::binary);
    ASSERT_TRUE(output.good());
    output.write(reinterpret_cast<const char*>(y.get()), static_cast<std::streamsize>(byteSize));
    ASSERT_TRUE(output.good());
}
