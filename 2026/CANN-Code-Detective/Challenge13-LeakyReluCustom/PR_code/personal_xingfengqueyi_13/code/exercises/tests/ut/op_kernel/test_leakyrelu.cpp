/*!
 * \file test_leakyrelu.cpp
 * \brief Leakyrelu 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 输入数据由 samples/sample.py 生成（SAMPLE_DIR/input/x.bin），
 * 输出写入 SAMPLE_DIR/output/y.bin，由 samples/sample.py verify 与 golden 比对。
 */

#include "leakyrelu_tiling.h"
#include "../../../op_kernel/leakyrelu.cpp"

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

class LeakyreluKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "LeakyreluKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "LeakyreluKernelTest TearDown" << endl;
    }
};

TEST_F(LeakyreluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(LeakyreluTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = size * sizeof(float);
    constexpr size_t yByteSize = size * sizeof(float);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    {
        std::ifstream f(root + "/input/x.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(x), xByteSize);
        ASSERT_EQ(f.gcount(), xByteSize);
    }

    // tiling 数据与 op_host/leakyrelu_tiling.cpp 的赋值保持一致（totalLength、tileNum、negativeSlope）
    LeakyreluTilingData* tilingData = reinterpret_cast<LeakyreluTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 16;
    tilingData->negativeSlope = 0.01f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // 直接实例化 float 版本的模板核函数（与 tiling_key 的 DT_X=float 实例对应）
    ICPU_RUN_KF((leakyrelu<float>), numBlocks, x, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 samples/sample.py verify 比对
    std::vector<uint8_t> yHost(yByteSize);
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
