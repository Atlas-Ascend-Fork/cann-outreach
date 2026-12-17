/*!
 * \file test_less_equal.cpp
 * \brief LessEqual 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "less_equal_tiling.h"
#include "../../../op_kernel/less_equal.cpp"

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

class LessEqualKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "LessEqualKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "LessEqualKernelTest TearDown" << endl;
    }
};

TEST_F(LessEqualKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(LessEqualTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t x1ByteSize = 16384 * 4;
    constexpr size_t x2ByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 1;
    std::vector<uint8_t> x1Host(x1ByteSize);
    std::vector<uint8_t> x2Host(x2ByteSize);
    std::vector<uint8_t> yHost(yByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    // RAII: ASSERT_* below returns from the test body on failure, so use owning
    // pointers instead of raw GmAlloc/GmFree pairs to avoid leaking GM.
    struct GmDeleter {
        void operator()(uint8_t* p) const { if (p != nullptr) { AscendC::GmFree(p); } }
    };
    using GmPtr = std::unique_ptr<uint8_t, GmDeleter>;
    GmPtr x1(static_cast<uint8_t*>(AscendC::GmAlloc(x1ByteSize)));
    GmPtr x2(static_cast<uint8_t*>(AscendC::GmAlloc(x2ByteSize)));
    GmPtr y(static_cast<uint8_t*>(AscendC::GmAlloc(yByteSize)));
    GmPtr workspace(static_cast<uint8_t*>(AscendC::GmAlloc(32)));
    GmPtr tiling(static_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize)));
    
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1.get()), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2.get()), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/less_equal_tiling_data.h 中的字段定义
    //         参考 op_host/less_equal_tiling.cpp 中的 tiling 计算逻辑
    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling.get());
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/less_equal_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((::less_equal<1>), numBlocks, x1.get(), x2.get(), y.get(), workspace.get(), tiling.get());
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y.get(), yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
}
