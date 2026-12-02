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

using namespace std;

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
    constexpr size_t yByteSize = 16384 * 1;  // bool 输出：1 字节/元素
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

    // tilingData 字段与 op_kernel/less_equal_tiling_data.h 的定义保持一致，
    // 赋值参考 op_host/less_equal_tiling.cpp 中的 tiling 计算逻辑
    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = 512;  // 256 的倍数，满足 Compare/Select/Cast 对齐约束

    // tilingKey 与 op_host/less_equal_tiling.cpp 中 ASCENDC_TPL_SEL_PARAM 选择的实例对应
    // （DT_X1 datatype 模式下按 dtype 实例化；ICPU 调试用 1 表示 float 实例）
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF((less_equal<float>), numBlocks, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对（bool 1 字节/元素）
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
