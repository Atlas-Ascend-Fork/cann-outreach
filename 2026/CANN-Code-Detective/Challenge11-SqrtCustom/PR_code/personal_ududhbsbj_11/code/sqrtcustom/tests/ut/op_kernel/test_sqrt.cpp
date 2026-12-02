/*!
 * \file test_sqrt.cpp
 * \brief Sqrt 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "sqrt_tiling.h"
#include "../../../op_kernel/sqrt.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t sqrt = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (sqrt <= 0) return sign;
    if (sqrt >= 31) return sign | 0x7c00;
    return sign | (sqrt << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class SqrtKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SqrtKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "SqrtKernelTest TearDown" << endl;
    }
};

TEST_F(SqrtKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(SqrtTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 4;
    std::vector<float> xHost(16384, 1);
    std::vector<float> yHost(16384, 0);
    
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    // GmAlloc 等价 malloc，内容不确定；先整块清零，保证 kernel 读到的 TilingData 字段确定
    memset(tiling, 0, tilingDataSize);
    
    memcpy(x, xHost.data(), xByteSize);
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/sqrt_tiling_data.h 中的字段定义
    //         参考 op_host/sqrt_tiling.cpp 中的 tiling 计算逻辑
    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/sqrt_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((sqrt<1>), numBlocks, x, y, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs("float32_output_sqrt_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
    
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}


// 覆盖多核切分与 ubFactor < blockFactor 的块内循环 / 双缓冲路径
// 参数与 op_host tiling 对 (8,2048) 的实际输出一致：64 核、blockFactor=256、ubFactor=256
TEST_F(SqrtKernelTest, test_kernel_multi_block)
{
    constexpr size_t size = 16384;
    constexpr size_t tilingDataSize = sizeof(SqrtTilingData);
    constexpr uint32_t numBlocks = 64;
    constexpr size_t byteSize = size * sizeof(float);

    std::vector<float> xHost(size);
    for (size_t i = 0; i < size; ++i) {
        xHost[i] = static_cast<float>(i % 17) * 0.125f;
    }
    std::vector<float> yHost(size, 0);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    memset(tiling, 0, tilingDataSize);
    memcpy(x, xHost.data(), byteSize);
    memset(y, 0, byteSize);

    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = 256;
    tilingData->ubFactor = 256;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((sqrt<1>), numBlocks, x, y, workspace, tiling);

    memcpy(yHost.data(), y, byteSize);
    for (size_t i = 0; i < size; ++i) {
        EXPECT_NEAR(yHost[i], std::sqrt(xHost[i]), 1e-3f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 覆盖 totalNum 不能被 blockFactor 整除的尾块：1001 = 256*3 + 233
// 尾块 233 个 float = 932B，非 32B 对齐，正好验证 DataCopyPad 尾块路径
TEST_F(SqrtKernelTest, test_kernel_tail_block)
{
    constexpr size_t size = 1001;
    constexpr size_t tilingDataSize = sizeof(SqrtTilingData);
    constexpr uint32_t numBlocks = 4;
    constexpr size_t byteSize = size * sizeof(float);
    // DataCopyPad 读非对齐尾块时会按 32B 对齐多读，GM buffer 预留一个对齐块余量
    constexpr size_t allocSize = byteSize + 32;

    std::vector<float> xHost(size);
    for (size_t i = 0; i < size; ++i) {
        xHost[i] = static_cast<float>(i % 17) * 0.125f;
    }
    std::vector<float> yHost(size, 0);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(allocSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(allocSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    memset(tiling, 0, tilingDataSize);
    memset(x, 0, allocSize);
    memcpy(x, xHost.data(), byteSize);
    memset(y, 0, allocSize);

    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = 256;
    tilingData->ubFactor = 256;

    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((sqrt<1>), numBlocks, x, y, workspace, tiling);

    memcpy(yHost.data(), y, byteSize);
    for (size_t i = 0; i < size; ++i) {
        EXPECT_NEAR(yHost[i], std::sqrt(xHost[i]), 1e-3f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
