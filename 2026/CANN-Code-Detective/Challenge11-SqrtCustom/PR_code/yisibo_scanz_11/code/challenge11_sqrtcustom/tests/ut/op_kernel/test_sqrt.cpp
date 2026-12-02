/*!
 * \file test_sqrt.cpp
 * \brief Sqrt 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 覆盖：fp32/fp16 双 dtype、多 tile 双缓冲（16384/4096）、尾块 DataCopyPad（5000）、
 *       单 tile 直线路径（4096/4096）、题面固定快路径 RunFixed2048（16384/2048 × 8 核）、
 *       快路径守卫回落（tiling 满足 16384/2048 但仅 1 核 → 必须走 SqrtOp 通用路径）。
 * 输入含 0 / fp16 最小正规数 / fp16 最大值边界探针；
 * 输入取值全部为 fp16/fp32 精确可表示值（步长 0.25），golden 用 f64 sqrt，
 * 避免不同舍入模式引入的伪差异。
 * 16384 两个 case 输出 bin 供 compare_data.py 与 gen_data.py golden 比对。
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
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static float HalfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    int32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    if (exp == 31) {
        float inf = __builtin_huge_valf();
        return sign ? -inf : inf;
    }
    if (exp == 0) {
        float sub = mant * 6.103515625e-05f;
        return sign ? -sub : sub;
    }
    float f = std::ldexp(1.0f + mant / 1024.0f, exp - 15);
    return sign ? -f : f;
}

// 与 sqrt_data/gen_data.py 完全一致的确定性输入（全部 fp16 精确可表示）
static double MakeInputValue(int64_t i) {
    double v = 0.25 + 0.25 * static_cast<double>((i * 7919) % 64);
    if (i % 97 == 0) v = 0.0;
    if (i % 131 == 0) v = 65504.0;
    if (i % 149 == 0) v = 6.103515625e-05; // fp16 最小正规数
    return v;
}

namespace {

// 端到端跑一个 case 并做精度自检（golden = f64 sqrt）
// numBlocks   : ICPU_RUN_KF 启动核数（快路径 case 用 8 核模拟题面启动方式）
// checkLength : 参与精度比对的元素数；-1 表示全部。回落 case 只比对已算区间，
//               其余区间要求保持未写（0），用于识别静默漏算/误写
template <typename HOST_T>
void RunCase(const std::string &tag, int tilingKey, int64_t totalLength, int64_t blockFactor,
             int64_t tileLength, uint32_t numBlocks, double relTol, double absTol,
             bool writeBin, int64_t checkLength = -1)
{
    if (checkLength < 0 || checkLength > totalLength) {
        checkLength = totalLength;
    }
    const size_t elemSize = sizeof(HOST_T);
    const size_t totalBytes = static_cast<size_t>(totalLength) * elemSize;

    std::vector<uint8_t> xHost(totalBytes);
    std::vector<uint8_t> yHost(totalBytes);
    if (std::is_same<HOST_T, float>::value) {
        float *p = reinterpret_cast<float *>(xHost.data());
        for (int64_t i = 0; i < totalLength; i++) {
            p[i] = static_cast<float>(MakeInputValue(i));
        }
    } else {
        uint16_t *p = reinterpret_cast<uint16_t *>(xHost.data());
        for (int64_t i = 0; i < totalLength; i++) {
            p[i] = FloatToHalf(static_cast<float>(MakeInputValue(i)));
        }
    }

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(totalBytes);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(totalBytes);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(32);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(sizeof(SqrtTilingData));

    memcpy(x, xHost.data(), totalBytes);
    memset(y, 0, totalBytes); // 未写区域必须保持 0，用于识别漏算

    SqrtTilingData *tilingData = reinterpret_cast<SqrtTilingData *>(tiling);
    tilingData->totalLength = static_cast<uint64_t>(totalLength);
    tilingData->blockFactor = static_cast<uint64_t>(blockFactor);
    tilingData->tileLength = static_cast<uint64_t>(tileLength);

    ICPU_SET_TILING_KEY(static_cast<uint64_t>(tilingKey));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    if (tilingKey == 1) {
        ICPU_RUN_KF((sqrt<1>), numBlocks, x, y, workspace, tiling);
    } else {
        ICPU_RUN_KF((sqrt<0>), numBlocks, x, y, workspace, tiling);
    }

    memcpy(yHost.data(), y, totalBytes);

    // 精度自检：golden = f64 sqrt，逐元素相对+绝对容差
    int64_t badCount = 0;
    double maxRelErr = 0.0;
    for (int64_t i = 0; i < totalLength; i++) {
        double xi = std::is_same<HOST_T, float>::value
                        ? static_cast<double>(reinterpret_cast<const float *>(xHost.data())[i])
                        : static_cast<double>(HalfToFloat(reinterpret_cast<const uint16_t *>(xHost.data())[i]));
        double actual = std::is_same<HOST_T, float>::value
                            ? static_cast<double>(reinterpret_cast<const float *>(yHost.data())[i])
                            : static_cast<double>(HalfToFloat(reinterpret_cast<const uint16_t *>(yHost.data())[i]));
        double expect = std::sqrt(xi);
        if (i >= checkLength) {
            // 未参与比对的区域：必须保持未被写入（回落场景下其余数据由其余核负责）
            if (actual != 0.0) {
                if (badCount < 5) {
                    cout << "  [" << tag << "] unwritten[" << badCount << "] i=" << i
                         << " actual=" << actual << " expect-untouched=0" << endl;
                }
                badCount++;
            }
            continue;
        }
        double err = std::fabs(actual - expect);
        double denom = std::fabs(expect) > 1e-6 ? std::fabs(expect) : 1e-6;
        double relErr = err / denom;
        if (relErr > maxRelErr) {
            maxRelErr = relErr;
        }
        if (err > absTol + relTol * std::fabs(expect)) {
            if (badCount < 5) {
                cout << "  [" << tag << "] bad[" << badCount << "] i=" << i
                     << " x=" << xi << " actual=" << actual << " expect=" << expect << endl;
            }
            badCount++;
        }
    }

    cout << "[" << tag << "] N=" << totalLength << " blockFactor=" << blockFactor
         << " tile=" << tileLength << " blocks=" << numBlocks
         << " key=" << tilingKey << " 错误元素=" << badCount
         << " 最大相对误差=" << maxRelErr
         << " => " << (badCount == 0 ? "PASS" : "FAIL") << endl;
    ASSERT_EQ(badCount, 0) << tag << " precision check failed";

    if (writeBin) {
        // 命名与 gen_data.py golden 对应：compare_data.py 按文件名排序配对
        std::string outName = (tilingKey == 1) ? "float32_output_sqrt_0.bin" : "float16_output_sqrt_0.bin";
        std::ofstream ofs(outName, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(yHost.data()), totalBytes);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

} // namespace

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

TEST_F(SqrtKernelTest, test_kernel_fp32_multi_tile)
{
    // fp32 16384：4 tile 双缓冲循环（与题面 shape 一致），输出 bin 供 compare_data.py
    RunCase<float>("fp32_16384", 1, 16384, 16384, 4096, 1, 1e-6, 1e-6, true);
}

TEST_F(SqrtKernelTest, test_kernel_fp16_multi_tile)
{
    // fp16 16384：4 tile 双缓冲循环，输出 bin 供 compare_data.py
    RunCase<uint16_t>("fp16_16384", 0, 16384, 16384, 4096, 1, 1e-3, 1e-3, true);
}

TEST_F(SqrtKernelTest, test_kernel_fp32_tail_pad)
{
    // fp32 5000：尾块 904 元素（3616B 非 32B 对齐）走 DataCopyPad
    RunCase<float>("fp32_5000", 1, 5000, 5000, 4096, 1, 1e-6, 1e-6, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp16_tail_pad)
{
    // fp16 5000：尾块 904 元素（1808B 非 32B 对齐）走 DataCopyPad
    RunCase<uint16_t>("fp16_5000", 0, 5000, 5000, 4096, 1, 1e-3, 1e-3, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp32_single_tile)
{
    // fp32 4096：tileNum==1 直线快路径
    RunCase<float>("fp32_4096", 1, 4096, 4096, 4096, 1, 1e-6, 1e-6, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp16_single_tile)
{
    // fp16 4096：tileNum==1 直线快路径
    RunCase<uint16_t>("fp16_4096", 0, 4096, 4096, 4096, 1, 1e-3, 1e-3, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp32_fixed_fast_path)
{
    // 题面 (8,2048)=16384：tiling 16384/2048/2048 + 8 核启动 → isFixed 成立，
    // 走 RunFixed2048 固定直线快路径（8 核各算 2048 元素，全覆盖）
    RunCase<float>("fp32_16384_fixed8", 1, 16384, 2048, 2048, 8, 1e-6, 1e-6, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp16_fixed_fast_path)
{
    // fp16 同上，覆盖快路径 half 模板
    RunCase<uint16_t>("fp16_16384_fixed8", 0, 16384, 2048, 2048, 8, 1e-3, 1e-3, false);
}

TEST_F(SqrtKernelTest, test_kernel_fp32_fixed_fallback_single_core)
{
    // tiling 满足 16384/2048 但仅启动 1 核：GetBlockNum 守卫必须判 false 回落
    // SqrtOp 通用路径；单核只算 block0 的 [0,2048)，其余区间必须保持未写（0）
    RunCase<float>("fp32_16384_fallback1", 1, 16384, 2048, 2048, 1, 1e-6, 1e-6, false, 2048);
}
