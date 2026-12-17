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
    constexpr uint32_t numBlocks = 16;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<uint8_t> xHost(xByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    const auto releaseGm = [](uint8_t* data) { AscendC::GmFree(data); };
    using GmBuffer = std::unique_ptr<uint8_t, decltype(releaseGm)>;
    const GmBuffer xBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(xByteSize)), releaseGm);
    const GmBuffer yBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(yByteSize)), releaseGm);
    const GmBuffer workspaceBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(32)), releaseGm);
    const GmBuffer tilingBuffer(static_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize)), releaseGm);
    auto* x = xBuffer.get();
    auto* y = yBuffer.get();
    auto* workspace = workspaceBuffer.get();
    auto* tiling = tilingBuffer.get();
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/silu_tiling_data.h 中的字段定义
    //         参考 op_host/silu_tiling.cpp 中的 tiling 计算逻辑
    SiluTilingData* tilingData = reinterpret_cast<SiluTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = 1024;
    tilingData->ubFactor = 1024;
    
    // TODO: tilingKey 应与 op_host/silu_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((silu<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
}
