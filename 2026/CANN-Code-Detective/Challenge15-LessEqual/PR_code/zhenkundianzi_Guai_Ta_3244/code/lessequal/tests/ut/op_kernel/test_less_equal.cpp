/*!
 * \file test_less_equal.cpp
 * \brief LessEqual 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 *
 * 覆盖路径（对应 op_kernel/less_equal.h 的分支）：
 *   1. 单核 + UB 整块循环   : numBlocks=1, blockFactor=totalNum, ubFactor=8192（2 轮无尾块）
 *   2. 多核均分            : numBlocks=4, blockFactor=4096, 每核整块
 *   3. 空核路径            : numBlocks > ceil(total/blockFactor), 末核 blockLength_==0
 *   4. UB 分块 + 尾块 + 尾核: ubFactor < blockFactor, 末轮 currentNum < ubFactor;
 *                             末核 blockLength_ < blockFactor
 *   5. fp16 路径           : tilingKey=0, less_equal<0>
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

// 注意：不要在此处 using namespace std —— tikicpulib.h 会引入 std::less_equal，
// 与本文件第 17 行包含的全局 kernel 函数 less_equal 同名冲突

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static float HalfToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;  // 按输入数据场景简化：denormal 近似为 0
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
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

// 加载 golden 输入（16384 个 float，对应 {8, 2048}）
static void LoadInputs(const std::string& root, std::vector<float>& x1f, std::vector<float>& x2f)
{
    constexpr size_t totalNum = 16384;
    x1f.resize(totalNum);
    x2f.resize(totalNum);
    { std::ifstream f(root + "/input/x1.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x1f.data()), totalNum * sizeof(float)); ASSERT_EQ(f.gcount(), (std::streamsize)(totalNum * sizeof(float))); }
    { std::ifstream f(root + "/input/x2.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(x2f.data()), totalNum * sizeof(float)); ASSERT_EQ(f.gcount(), (std::streamsize)(totalNum * sizeof(float))); }
}

// 通用执行 + 校验：按给定 tiling 跑 kernel，逐元素与期望比对
static void RunKernelAndVerify(uint64_t tilingKey, uint32_t numBlocks,
                               int64_t totalNum, int64_t blockFactor, int64_t ubFactor,
                               const std::vector<uint8_t>& x1Bytes,
                               const std::vector<uint8_t>& x2Bytes,
                               const std::vector<uint8_t>& expected,
                               std::vector<uint8_t>& yOut,
                               const char* caseName)
{
    const size_t tilingDataSize = sizeof(LessEqualTilingData);
    const size_t yByteSize = static_cast<size_t>(totalNum);

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1Bytes.size());
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2Bytes.size());
    uint8_t* y  = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    std::memcpy(x1, x1Bytes.data(), x1Bytes.size());
    std::memcpy(x2, x2Bytes.data(), x2Bytes.size());
    std::memset(y, 0xAB, yByteSize);  // 哨兵值：未被 kernel 写到的位置不会被误判为正确

    LessEqualTilingData* tilingData = reinterpret_cast<LessEqualTilingData*>(tiling);
    tilingData->totalNum = totalNum;
    tilingData->blockFactor = blockFactor;
    tilingData->ubFactor = ubFactor;

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    if (tilingKey == 1) {
        ICPU_RUN_KF((less_equal<1>), numBlocks, x1, x2, y, workspace, tiling);
    } else {
        ICPU_RUN_KF((less_equal<0>), numBlocks, x1, x2, y, workspace, tiling);
    }

    yOut.resize(yByteSize);
    std::memcpy(yOut.data(), y, yByteSize);

    size_t mismatch = 0;
    size_t firstMismatchIdx = 0;
    for (size_t i = 0; i < yByteSize; ++i) {
        if (yOut[i] != expected[i]) {
            if (mismatch == 0) firstMismatchIdx = i;
            ++mismatch;
        }
    }
    EXPECT_EQ(mismatch, 0u)
        << caseName << ": " << mismatch << "/" << yByteSize
        << " elements mismatch, first at index " << firstMismatchIdx;

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

static std::vector<uint8_t> Fp32InputsToBytes(const std::vector<float>& v)
{
    std::vector<uint8_t> bytes(v.size() * sizeof(float));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> Fp32InputsToHalfBytes(const std::vector<float>& v)
{
    std::vector<uint8_t> bytes(v.size() * sizeof(uint16_t));
    uint16_t* h = reinterpret_cast<uint16_t*>(bytes.data());
    for (size_t i = 0; i < v.size(); ++i) {
        h[i] = FloatToHalf(v[i]);
    }
    return bytes;
}

// 用例 1：基线——单核 + UB 分块整块循环（16384/8192=2 轮，无尾块），y.bin 落盘供 compare_data.py 比对
// 注意：ubFactor 不能取 16384 —— InitBuffer 的 UB 需求（x1/x2 队列各 2*16384*4B 等）
// 会超过 CPU 模拟器的 UB 池上限（196608B），TPipe::InitBuffer 会直接 abort。
// 真实 tiling（op_host）经 256 对齐与 blockFactor 截断后也不会给出这么大的 ubFactor。
TEST_F(LessEqualKernelTest, test_kernel_run_single_core)
{
    constexpr size_t totalNum = 16384;
    constexpr int64_t ubFactor = 8192;  // UB 占用约 160KB < 196608B 池上限

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> x1f, x2f;
    ASSERT_NO_FATAL_FAILURE(LoadInputs(root, x1f, x2f));

    std::vector<uint8_t> expected(totalNum);
    for (size_t i = 0; i < totalNum; ++i) {
        expected[i] = (x1f[i] <= x2f[i]) ? 1 : 0;
    }

    std::vector<uint8_t> yOut;
    ASSERT_NO_FATAL_FAILURE(RunKernelAndVerify(
        /*tilingKey=*/1, /*numBlocks=*/1,
        /*totalNum=*/totalNum, /*blockFactor=*/totalNum, ubFactor,
        Fp32InputsToBytes(x1f), Fp32InputsToBytes(x2f),
        expected, yOut, "single_core"));

    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(yOut.data()), yOut.size()); }
}

// 用例 2：多核均分——4 核，每核一个整块 4096，无尾块
TEST_F(LessEqualKernelTest, test_kernel_run_multi_core_even_split)
{
    constexpr size_t totalNum = 16384;
    constexpr uint32_t numBlocks = 4;
    constexpr int64_t blockFactor = 4096;

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> x1f, x2f;
    ASSERT_NO_FATAL_FAILURE(LoadInputs(root, x1f, x2f));

    std::vector<uint8_t> expected(totalNum);
    for (size_t i = 0; i < totalNum; ++i) {
        expected[i] = (x1f[i] <= x2f[i]) ? 1 : 0;
    }

    std::vector<uint8_t> yOut;
    ASSERT_NO_FATAL_FAILURE(RunKernelAndVerify(
        /*tilingKey=*/1, numBlocks,
        /*totalNum=*/totalNum, blockFactor, /*ubFactor=*/blockFactor,
        Fp32InputsToBytes(x1f), Fp32InputsToBytes(x2f),
        expected, yOut, "multi_core_even_split"));
}

// 用例 3：空核路径——实际只需 4 核（ceil(16384/4096)），却以 5 块启动，
// 第 5 核 startOffset >= totalNum，走 Init 中 blockLength_=0 的提前退出分支
TEST_F(LessEqualKernelTest, test_kernel_run_multi_core_with_idle_block)
{
    constexpr size_t totalNum = 16384;
    constexpr uint32_t numBlocks = 5;
    constexpr int64_t blockFactor = 4096;

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> x1f, x2f;
    ASSERT_NO_FATAL_FAILURE(LoadInputs(root, x1f, x2f));

    std::vector<uint8_t> expected(totalNum);
    for (size_t i = 0; i < totalNum; ++i) {
        expected[i] = (x1f[i] <= x2f[i]) ? 1 : 0;
    }

    std::vector<uint8_t> yOut;
    ASSERT_NO_FATAL_FAILURE(RunKernelAndVerify(
        /*tilingKey=*/1, numBlocks,
        /*totalNum=*/totalNum, blockFactor, /*ubFactor=*/blockFactor,
        Fp32InputsToBytes(x1f), Fp32InputsToBytes(x2f),
        expected, yOut, "multi_core_with_idle_block"));
}

// 用例 4：UB 分块 + 核内尾块 + 尾核不满块
//   numBlocks=3, blockFactor=6144: 核0/核1 各 6144，核2 只有 4096（尾核不满块）
//   ubFactor=3072: 核0/核1 各 2 轮整块；核2 为 3072 + 1024（最后一轮为尾块）
TEST_F(LessEqualKernelTest, test_kernel_run_ub_block_and_tail)
{
    constexpr size_t totalNum = 16384;
    constexpr uint32_t numBlocks = 3;
    constexpr int64_t blockFactor = 6144;
    constexpr int64_t ubFactor = 3072;

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> x1f, x2f;
    ASSERT_NO_FATAL_FAILURE(LoadInputs(root, x1f, x2f));

    std::vector<uint8_t> expected(totalNum);
    for (size_t i = 0; i < totalNum; ++i) {
        expected[i] = (x1f[i] <= x2f[i]) ? 1 : 0;
    }

    std::vector<uint8_t> yOut;
    ASSERT_NO_FATAL_FAILURE(RunKernelAndVerify(
        /*tilingKey=*/1, numBlocks,
        /*totalNum=*/totalNum, blockFactor, ubFactor,
        Fp32InputsToBytes(x1f), Fp32InputsToBytes(x2f),
        expected, yOut, "ub_block_and_tail"));
}

// 用例 5：fp16 路径（tilingKey=0 -> less_equal<0>），多核 + UB 尾块
//   期望值按 half 舍入后的输入计算，避免宿主端 float 与 kernel 端 half 精度差异导致误报
TEST_F(LessEqualKernelTest, test_kernel_run_fp16_multi_core_tail)
{
    constexpr size_t totalNum = 16384;
    constexpr uint32_t numBlocks = 4;
    constexpr int64_t blockFactor = 4096;
    constexpr int64_t ubFactor = 1024;

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");

    std::vector<float> x1f, x2f;
    ASSERT_NO_FATAL_FAILURE(LoadInputs(root, x1f, x2f));

    std::vector<uint8_t> expected(totalNum);
    for (size_t i = 0; i < totalNum; ++i) {
        float x1h = HalfToFloat(FloatToHalf(x1f[i]));
        float x2h = HalfToFloat(FloatToHalf(x2f[i]));
        expected[i] = (x1h <= x2h) ? 1 : 0;
    }

    std::vector<uint8_t> yOut;
    ASSERT_NO_FATAL_FAILURE(RunKernelAndVerify(
        /*tilingKey=*/0, numBlocks,
        /*totalNum=*/totalNum, blockFactor, ubFactor,
        Fp32InputsToHalfBytes(x1f), Fp32InputsToHalfBytes(x2f),
        expected, yOut, "fp16_multi_core_tail"));
}