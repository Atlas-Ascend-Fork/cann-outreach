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
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    // 输入模式与 gen_data.py 保持一致：input=(i%16-8)*0.25, x1=(i%8-4)*0.5, x2=(i%4-2)
    std::vector<float> inputHost(16384, 1);
    std::vector<float> x1Host(16384, 1);
    std::vector<float> x2Host(16384, 1);
    std::vector<float> yHost(16384, 0);
    for (size_t i = 0; i < 16384; i++) {
        int64_t j = static_cast<int64_t>(i);
        inputHost[i] = static_cast<float>((j % 16) - 8) * 0.25f;
        x1Host[i] = static_cast<float>((j % 8) - 4) * 0.5f;
        x2Host[i] = static_cast<float>((j % 4) - 2);
    }

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memcpy(input, inputHost.data(), xByteSize);
    memcpy(x1, x1Host.data(), xByteSize);
    memcpy(x2, x2Host.data(), xByteSize);

    // 字段顺序与 op_kernel/addcmul_tiling_data.h、op_host/addcmul_tiling.cpp 一致
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 8;      // 与 op_host/addcmul_tiling.cpp 中 TILE_NUM 一致
    tilingData->value = 0.5f;     // 与 gen_data.py 中 golden 计算所用 value 一致

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // 直接实例化 float 版本的模板核函数（与 tiling_key 的 DT_X=float 实例对应）
    ICPU_RUN_KF((addcmul<float>), numBlocks, input, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs("float32_output_addcmul_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// float16 内核实例 UT：逐元素用 gtest 断言，不写 bin，避免覆盖 float32 golden 比对产物
TEST_F(AddcmulKernelTest, test_kernel_run_half)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(AddcmulTilingData);
    constexpr uint32_t numBlocks = 1;
    constexpr size_t xByteSize = size * sizeof(half);
    constexpr size_t yByteSize = size * sizeof(half);
    constexpr float value = 0.5f;

    std::vector<half> inputHost(size);
    std::vector<half> x1Host(size);
    std::vector<half> x2Host(size);
    std::vector<float> expectHost(size);
    for (size_t i = 0; i < size; i++) {
        int64_t j = static_cast<int64_t>(i);
        float a = static_cast<float>((j % 16) - 8) * 0.25f;
        float b = static_cast<float>((j % 8) - 4) * 0.5f;
        float c = static_cast<float>((j % 4) - 2);
        inputHost[i] = half(a);
        x1Host[i] = half(b);
        x2Host[i] = half(c);
        // a、b、c、b*c、value*b*c 均为 0.25 的整数倍，half 可精确表示，
        // 因此期望值可直接用 float 运算得到。
        expectHost[i] = a + value * b * c;
    }

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memcpy(input, inputHost.data(), xByteSize);
    memcpy(x1, x1Host.data(), xByteSize);
    memcpy(x2, x2Host.data(), xByteSize);

    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 8;
    tilingData->value = value;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // half 实例（与 tiling_key 的 DT_X=float16 实例对应）
    ICPU_RUN_KF((addcmul<half>), numBlocks, input, x1, x2, y, workspace, tiling);

    // 不写 bin：直接读取输出缓冲区逐元素断言，避免覆盖 float32 golden 比对产物
    const half* out = reinterpret_cast<const half*>(y);
    size_t mismatch = 0;
    for (size_t i = 0; i < size; i++) {
        float actual = static_cast<float>(out[i]);
        if (actual != expectHost[i]) {
            mismatch++;
        }
        EXPECT_FLOAT_EQ(actual, expectHost[i]) << "float16 index " << i;
    }
    EXPECT_EQ(mismatch, 0u);
    cout << "float16 elementwise check: " << size << " elements, mismatches=" << mismatch << endl;

    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
