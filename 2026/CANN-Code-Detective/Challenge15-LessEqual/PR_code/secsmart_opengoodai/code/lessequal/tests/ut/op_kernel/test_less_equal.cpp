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
#include "gtest/gtest.h"
#include "tikicpulib.h"

// 注意：这里不能写 `using namespace std;`——标准库的 std::less_equal 与核函数 less_equal 同名，
//       下面 ICPU_RUN_KF((less_equal<1>), ...) 里的无限定名会有歧义，编译不过；标准库名统一加 std:: 前缀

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
        std::cout << "LessEqualKernelTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "LessEqualKernelTest TearDown" << std::endl;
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
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2), 65536); ASSERT_EQ(f.gcount(), 65536); }
    
    // tilingData 字段与 op_kernel/less_equal_tiling_data.h 一致，取值参考 op_host/less_equal_tiling.cpp 的 tiling 计算：
    //   totalNum = 元素总数；blockFactor = 每核元素数（numBlocks=1，单核处理全部 16384 个元素）；
    //   ubFactor = 每轮 UB 循环的元素数，取 host 侧上限 UB_FACTOR_CAP = 4096（单核 4 轮），
    //   不能取 size：16384 个 float 一轮需要的 UB（两份输入 128KB + 掩码 64KB + 真值 64KB + 输出 16KB + half 32KB）
    //   超过 UB 容量 192KB
    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 4096;
    
    // tilingKey 与 op_host/less_equal_tiling.cpp 中 SetTilingKey 设置的值一致：float -> LESSEQUAL_TPL_SCH_MODE_1
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((less_equal<1>), numBlocks, x1, x2, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 samples/sample.py verify 比对（bool，逐元素精确）
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
