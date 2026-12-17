/*!
 * \file test_silu.cpp
 * \brief Silu 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "silu_tiling.h"
#include "../../../op_kernel/silu.cpp"

#include <array>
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

struct GmBufferDeleter {
    void operator()(uint8_t* buffer) const
    {
        AscendC::GmFree(buffer);
    }
};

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
    constexpr uint32_t numBlocks = 16;
    constexpr size_t blockSize = 1024;
    constexpr size_t tileSize = 256;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    {
        std::ifstream f(root + "/input/x.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(x), xByteSize);
        ASSERT_EQ(f.gcount(), static_cast<std::streamsize>(xByteSize));
    }
    
    SiluTilingData* tilingData = reinterpret_cast<SiluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = blockSize;
    tilingData->ubFactor = tileSize;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((silu<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(SiluKernelTest, float16MultipleTilesWithUnalignedTail)
{
    constexpr size_t count = 1027;
    constexpr size_t block = 528;
    constexpr size_t tile = 128;
    constexpr uint32_t cores = (count + block - 1) / block;
    constexpr float sentinel = -32.0f;
    constexpr float tolerance = 0.004f;
    constexpr size_t padding = 16;
    using GmBuffer = std::unique_ptr<uint8_t, GmBufferDeleter>;

    GmBuffer input(static_cast<uint8_t*>(AscendC::GmAlloc((count + padding) * sizeof(half))));
    GmBuffer output(static_cast<uint8_t*>(AscendC::GmAlloc((count + padding) * sizeof(half))));
    GmBuffer workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmBuffer tiling(static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SiluTilingData))));
    ASSERT_NE(input.get(), nullptr);
    ASSERT_NE(output.get(), nullptr);
    ASSERT_NE(workspace.get(), nullptr);
    ASSERT_NE(tiling.get(), nullptr);

    auto* x = reinterpret_cast<half*>(input.get());
    auto* y = reinterpret_cast<half*>(output.get());
    for (size_t i = 0; i < count + padding; ++i) {
        x[i] = static_cast<half>((static_cast<int>(i % 65) - 32) / 8.0f);
        y[i] = static_cast<half>(sentinel);
    }

    auto* data = reinterpret_cast<SiluTilingData*>(tiling.get());
    data->totalNum = count;
    data->blockFactor = block;
    data->ubFactor = tile;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((silu<0>), cores, input.get(), output.get(), workspace.get(), tiling.get());

    for (size_t i = 0; i < count; ++i) {
        const float value = static_cast<float>(x[i]);
        EXPECT_NEAR(static_cast<float>(y[i]), value / (1.0f + std::exp(-value)), tolerance) << i;
    }
    for (size_t i = count; i < count + padding; ++i) {
        EXPECT_EQ(static_cast<float>(y[i]), sentinel) << i;
    }
}
