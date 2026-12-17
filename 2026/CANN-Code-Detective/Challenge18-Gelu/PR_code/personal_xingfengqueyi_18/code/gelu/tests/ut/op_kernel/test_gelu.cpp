/*!
 * \file test_gelu.cpp
 * \brief Gelu 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 除导出 sample 比对用的 y.bin 外，每个用例都带 CPU 参考实现的逐点数值断言，
 * 并覆盖非 32B 对齐尾块、总量小于核数、多核尾核不满与 fp16 模板实例。
 */

#include "gelu_tiling.h"
#include "../../../op_kernel/gelu.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static constexpr size_t UB_BLOCK_BYTES = 32;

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

// fp16 位模式还原为 float；本用例输入范围在 [-10, 10]，不涉及次正规数
static float HalfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        return (sign != 0) ? -0.0f : 0.0f;
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

// float64 中间计算的参考实现：tanh 近似 Gelu
static double GeluReference(double x) {
    constexpr double kCubic = 0.044715;
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + kCubic * x * x * x)));
}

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

    // 分配 GM、输出填 NaN 后运行 kernel，返回按元素展开的 host 输出；
    // 运行失败时返回空 vector，由调用方断言
    static std::vector<float> RunKernel(const std::vector<float>& xHost, int64_t totalNum,
                                        int64_t blockFactor, int64_t ubFactor, uint32_t numBlocks,
                                        bool isFp16)
    {
        const size_t elemBytes = isFp16 ? 2 : 4;
        // GM 缓冲向上垫到 32B，避免 DataCopyPad 的对齐读越界到未分配内存
        const size_t rawBytes = static_cast<size_t>(totalNum) * elemBytes;
        const size_t gBytes = (rawBytes + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        const size_t tilingDataSize = sizeof(GeluTilingData);

        uint8_t* x = (uint8_t*)AscendC::GmAlloc(gBytes);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(gBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
        if (x == nullptr || y == nullptr || workspace == nullptr || tiling == nullptr) {
            ADD_FAILURE() << "GmAlloc failed for totalNum=" << totalNum;
            return {};
        }

        for (int64_t i = 0; i < totalNum; ++i) {
            if (isFp16) {
                uint16_t h = FloatToHalf(xHost[i]);
                memcpy(x + i * elemBytes, &h, sizeof(h));
            } else {
                memcpy(x + i * elemBytes, &xHost[i], sizeof(float));
            }
        }
        // 输出填 0xFF（float 下为 NaN）：kernel 漏写任何一段都会被数值断言捕获
        memset(y, 0xFF, gBytes);
        memset(workspace, 0, 32);
        memset(tiling, 0, tilingDataSize);

        GeluTilingData* tilingData = reinterpret_cast<GeluTilingData*>(tiling);
        tilingData->totalNum = totalNum;
        tilingData->blockFactor = blockFactor;
        tilingData->ubFactor = ubFactor;

        ICPU_SET_TILING_KEY(static_cast<uint64_t>(isFp16 ? 0 : 1));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        if (isFp16) {
            ICPU_RUN_KF((gelu<0>), numBlocks, x, y, workspace, tiling);
        } else {
            ICPU_RUN_KF((gelu<1>), numBlocks, x, y, workspace, tiling);
        }

        std::vector<float> yHost(static_cast<size_t>(totalNum), 0.0f);
        for (int64_t i = 0; i < totalNum; ++i) {
            if (isFp16) {
                uint16_t h = 0;
                memcpy(&h, y + i * elemBytes, sizeof(h));
                yHost[i] = HalfToFloat(h);
            } else {
                memcpy(&yHost[i], y + i * elemBytes, sizeof(float));
            }
        }

        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return yHost;
    }

    // 逐点比对：参考值用 float64 计算，容差按输出精度给定
    static void CheckAll(const std::vector<float>& xHost, const std::vector<float>& yHost, bool isFp16)
    {
        ASSERT_EQ(xHost.size(), yHost.size());
        const double atol = isFp16 ? 5e-3 : 1e-5;
        const double rtol = isFp16 ? 5e-3 : 1e-5;
        size_t mismatched = 0;
        size_t firstBad = 0;
        double firstRef = 0.0;
        for (size_t i = 0; i < xHost.size(); ++i) {
            // fp16 下 kernel 实际读到的是 half 量化后的值，参考实现同样以该值为准
            const double x = isFp16 ? static_cast<double>(HalfToFloat(FloatToHalf(xHost[i])))
                                    : static_cast<double>(xHost[i]);
            const double ref = GeluReference(x);
            const double got = static_cast<double>(yHost[i]);
            const bool ok = std::isfinite(got) && std::fabs(got - ref) <= atol + rtol * std::fabs(ref);
            if (!ok) {
                if (mismatched == 0) {
                    firstBad = i;
                    firstRef = ref;
                }
                ++mismatched;
            }
        }
        EXPECT_EQ(mismatched, 0u) << "first mismatch at index " << firstBad
                                  << ", expect=" << firstRef << ", actual=" << yHost[firstBad];
    }
};

// 主用例：与 samples/case.json 对齐的 (8, 2048) fp32，单核；同时导出 y.bin 供 sample.py 比对
TEST_F(GeluKernelTest, test_kernel_run)
{
    constexpr size_t size = 16384;
    constexpr uint32_t numBlocks = 1;

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> xHost(size, 0.0f);
    {
        std::ifstream f(root + "/input/x.bin", std::ios::binary);
        ASSERT_TRUE(f.good());
        f.read(reinterpret_cast<char*>(xHost.data()), size * sizeof(float));
        ASSERT_EQ(f.gcount(), static_cast<std::streamsize>(size * sizeof(float)));
    }

    // ubFactor 取 4096：fp32 全链路 UB 占用 24B/元素，96KB，低于 192KB 的 UB 上限
    std::vector<float> yHost =
        RunKernel(xHost, static_cast<int64_t>(size), static_cast<int64_t>(size), 4096, numBlocks, false);

    CheckAll(xHost, yHost, false);

    // 已知点断言：gelu(0)=0、gelu(1)≈0.841、gelu(-1)≈-0.158，参考值由 float64 公式计算
    {
        std::vector<float> probe{0.0f, 1.0f, -1.0f};
        std::vector<float> out = RunKernel(probe, 3, 8, 8, 1, false);
        ASSERT_EQ(out.size(), 3u);
        EXPECT_NEAR(out[0], 0.0, 1e-6);
        EXPECT_NEAR(out[1], GeluReference(1.0), 1e-5);
        EXPECT_NEAR(out[2], GeluReference(-1.0), 1e-5);
    }

    // 将 output 数据保存到 bin 文件供 sample.py 比对
    {
        std::ofstream ofs(root + "/output/y.bin", std::ios::binary);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(yHost.data()), size * sizeof(float));
        ASSERT_TRUE(ofs.good());
    }
}

// 多核 + 非 32B 对齐尾块：1001 元素按 4 核切分，尾核 233 元素且核内末块不满 ubFactor
TEST_F(GeluKernelTest, test_kernel_multi_core_unaligned_tail)
{
    constexpr int64_t totalNum = 1001;
    constexpr int64_t blockFactor = 256;
    constexpr int64_t ubFactor = 64;
    constexpr uint32_t numBlocks = 4;

    std::vector<float> xHost(totalNum);
    for (int64_t i = 0; i < totalNum; ++i) {
        xHost[i] = -10.0f + 20.0f * static_cast<float>(i) / static_cast<float>(totalNum - 1);
    }

    std::vector<float> yHost = RunKernel(xHost, totalNum, blockFactor, ubFactor, numBlocks, false);
    CheckAll(xHost, yHost, false);
}

// 总量小于核数：3 元素只用 1 个核，blockFactor/ubFactor 已按 32B 元素数对齐
TEST_F(GeluKernelTest, test_kernel_small_shape)
{
    constexpr int64_t totalNum = 3;
    constexpr int64_t blockFactor = 8;
    constexpr int64_t ubFactor = 8;
    constexpr uint32_t numBlocks = 1;

    std::vector<float> xHost{-1.5f, 0.0f, 7.25f};
    std::vector<float> yHost = RunKernel(xHost, totalNum, blockFactor, ubFactor, numBlocks, false);
    CheckAll(xHost, yHost, false);
}

// fp16 模板实例（tilingKey=0）+ 多核尾核不满：1000 元素按 blockFactor=64 切到 16 核，末核 40 元素
TEST_F(GeluKernelTest, test_kernel_fp16_multi_core)
{
    constexpr int64_t totalNum = 1000;
    constexpr int64_t blockFactor = 64;
    constexpr int64_t ubFactor = 32;
    constexpr uint32_t numBlocks = 16;

    std::vector<float> xHost(totalNum);
    for (int64_t i = 0; i < totalNum; ++i) {
        xHost[i] = -8.0f + 16.0f * static_cast<float>(i) / static_cast<float>(totalNum - 1);
    }

    std::vector<float> yHost = RunKernel(xHost, totalNum, blockFactor, ubFactor, numBlocks, true);
    CheckAll(xHost, yHost, true);
}
