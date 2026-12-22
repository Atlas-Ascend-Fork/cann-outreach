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
#include <cmath>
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
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    GeluTilingData* tilingData = reinterpret_cast<GeluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 1024;
    
    // Canonical float32 template key.
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((gelu<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    std::ifstream golden(root + "/golden/y.bin", std::ios::binary | std::ios::ate);
    ASSERT_TRUE(golden.good());
    ASSERT_EQ(golden.tellg(), static_cast<std::streamoff>(yByteSize));
    std::vector<float> expected(size);
    golden.seekg(0);
    ASSERT_TRUE(static_cast<bool>(golden.read(reinterpret_cast<char*>(expected.data()), yByteSize)));
    size_t bad = 0;
    for (size_t i = 0; i < size; ++i) {
        float actual;
        std::memcpy(&actual, yHost.data() + i * sizeof(float), sizeof(float));
        const double a = actual, b = expected[i];
        const bool close = a == b || (std::isnan(a) && std::isnan(b)) ||
            (std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= 1e-4 + 1e-4 * std::abs(b));
        bad += !close;
    }
    ASSERT_LE(bad, 1e-4 * size);
}
