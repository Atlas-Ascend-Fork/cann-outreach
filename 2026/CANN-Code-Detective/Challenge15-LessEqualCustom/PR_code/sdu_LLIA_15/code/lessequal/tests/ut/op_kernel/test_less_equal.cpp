/*!
 * \file test_less_equal.cpp
 * \brief LessEqual 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * - float32 用例保留 bin 输出，供 compare_data.py 做精度比对；
 * - float16 用例与非对齐尾块用例直接用 gtest 逐元素断言，不写 bin，
 *   避免污染 float32 的精度比对数据。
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

// float -> IEEE754 half 位模式（本测试的数据均可精确表示为 half）
static uint16_t FloatToHalfBits(float f)
{
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3FFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign); // 不涉及非规格化数
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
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

    constexpr size_t xByteSize = 16384 * 4;
    constexpr size_t yByteSize = 16384 * 1; // bool 输出，1 字节/元素
    // 输入模式与 gen_data.py 保持一致：x1=(i%16-8)*0.25, x2=(i%6-3)*0.5，比较结果真假兼有
    std::vector<float> x1Host(16384, 1);
    std::vector<float> x2Host(16384, 1);
    std::vector<uint8_t> yHost(16384, 0);
    for (size_t i = 0; i < 16384; i++) {
        int64_t j = static_cast<int64_t>(i);
        x1Host[i] = static_cast<float>((j % 16) - 8) * 0.25f;
        x2Host[i] = static_cast<float>((j % 6) - 3) * 0.5f;
    }

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    memcpy(x1, x1Host.data(), xByteSize);
    memcpy(x2, x2Host.data(), xByteSize);

    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalLength = size;
    tilingData->tileNum = 8; // 与 op_host/less_equal_tiling.cpp 中 TILE_NUM 一致

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    // 直接实例化 float 版本的模板核函数（与 tiling_key 的 DT_X=float 实例对应）
    ICPU_RUN_KF((::less_equal<float>), numBlocks, x1, x2, y, workspace, tiling);

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对（bool）
    memcpy(yHost.data(), y, yByteSize);
    { std::ofstream _ofs("bool_output_less_equal_0.bin", std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// float16 内核 UT：逐元素断言，不写 bin（避免污染 float32 精度比对）
TEST_F(LessEqualKernelTest, test_kernel_float16)
{
    constexpr size_t size = 16384;
    constexpr uint32_t numBlocks = 1;
    std::vector<uint16_t> x1Bits(size, 0);
    std::vector<uint16_t> x2Bits(size, 0);
    std::vector<uint8_t> expect(size, 0);
    for (size_t i = 0; i < size; ++i) {
        int64_t j = static_cast<int64_t>(i);
        float a = static_cast<float>((j % 16) - 8) * 0.25f;
        float b = static_cast<float>((j % 6) - 3) * 0.5f;
        x1Bits[i] = FloatToHalfBits(a);
        x2Bits[i] = FloatToHalfBits(b);
        expect[i] = (a <= b) ? 1 : 0;
    }

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(size * sizeof(uint16_t));
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(size * sizeof(uint16_t));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(LessEqualTilingData));
    memcpy(x1, x1Bits.data(), size * sizeof(uint16_t));
    memcpy(x2, x2Bits.data(), size * sizeof(uint16_t));

    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalLength = static_cast<int64_t>(size);
    tilingData->tileNum = 8;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((::less_equal<half>), numBlocks, x1, x2, y, workspace, tiling);

    std::vector<uint8_t> actual(size, 0);
    memcpy(actual.data(), y, size);
    int mismatches = 0;
    for (size_t i = 0; i < size; ++i) {
        if (actual[i] != expect[i]) {
            if (mismatches < 5) {
                cout << "float16 mismatch at " << i << ": actual=" << static_cast<int>(actual[i])
                     << " expect=" << static_cast<int>(expect[i]) << endl;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "float16 element-wise comparison failed";

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 非对齐长度 + 多核：验证最后一核/最后 tile 按剩余长度收尾，无漏数据
TEST_F(LessEqualKernelTest, test_kernel_unaligned_tail_multicore)
{
    constexpr size_t size = 100; // 非 32 倍数，且 8 核无法整除
    constexpr uint32_t numBlocks = 3;
    std::vector<float> x1Host(size), x2Host(size), expect(size, 0);
    for (size_t i = 0; i < size; ++i) {
        int64_t j = static_cast<int64_t>(i);
        x1Host[i] = static_cast<float>((j % 16) - 8) * 0.25f;
        x2Host[i] = static_cast<float>((j % 6) - 3) * 0.5f;
        expect[i] = (x1Host[i] <= x2Host[i]) ? 1 : 0;
    }

    size_t xByteSize = size * sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(size);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(LessEqualTilingData));
    memcpy(x1, x1Host.data(), xByteSize);
    memcpy(x2, x2Host.data(), xByteSize);

    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalLength = static_cast<int64_t>(size);
    tilingData->tileNum = 8;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((::less_equal<float>), numBlocks, x1, x2, y, workspace, tiling);

    std::vector<uint8_t> actual(size, 0);
    memcpy(actual.data(), y, size);
    int mismatches = 0;
    for (size_t i = 0; i < size; ++i) {
        if (actual[i] != expect[i]) {
            if (mismatches < 5) {
                cout << "tail mismatch at " << i << ": actual=" << static_cast<int>(actual[i])
                     << " expect=" << static_cast<int>(expect[i]) << endl;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "unaligned tail / multi-core comparison failed";

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
