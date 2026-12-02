/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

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


class AddcmulKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AddcmulKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "AddcmulKernelTest TearDown" << endl;
    }
};

TEST_F(AddcmulKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(AddcmulTilingData);
    constexpr uint32_t numBlocks = 8;  // 与 op_host SetBlockDim(8)、tilingData.tileNum=8 保持一致

    constexpr size_t byteSize = 16384 * 4;
    // 输入模式与 gen_data.py 保持一致：
    //   input = (i % 8 - 4) * 0.5，覆盖 [-2.0, 1.5]
    //   x1    = (i % 16 - 8) * 0.25，覆盖 [-2.0, 1.75]
    //   x2    = (i % 4) * 1.0，覆盖 [0.0, 3.0]
    std::vector<float> inputHost(16384, 1);
    std::vector<float> x1Host(16384, 1);
    std::vector<float> x2Host(16384, 1);
    std::vector<float> yHost(16384, 0);
    for (size_t i = 0; i < 16384; i++) {
        inputHost[i] = static_cast<float>((static_cast<int64_t>(i) % 8) - 4) * 0.5f;
        x1Host[i] = static_cast<float>((static_cast<int64_t>(i) % 16) - 8) * 0.25f;
        x2Host[i] = static_cast<float>(static_cast<int64_t>(i) % 4) * 1.0f;
    }

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memcpy(input, inputHost.data(), byteSize);
    memcpy(x1, x1Host.data(), byteSize);
    memcpy(x2, x2Host.data(), byteSize);

    // tilingData 字段与 op_kernel/addcmul_tiling_data.h 中字段定义、
    // op_host/addcmul_tiling.cpp 中 tiling 计算逻辑保持一致
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 8;        // 与 op_host/addcmul_tiling.cpp 中 TILE_NUM 一致
    tilingData->value = 1.0f;       // 与 gen_data.py 中 golden 计算所用 value 一致

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // 直接实例化 float 版本的模板核函数（与 tiling_key 的 DT_X=float 实例对应）
    ICPU_RUN_KF((addcmul<float>), numBlocks, input, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, byteSize);
    { std::ofstream _ofs("float32_output_addcmul_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), byteSize); }

    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
