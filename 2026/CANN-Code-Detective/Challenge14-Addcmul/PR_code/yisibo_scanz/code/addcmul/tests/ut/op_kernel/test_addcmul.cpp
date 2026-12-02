/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 覆盖路径：fp32 固定 8核x2048（key 1）/ fp32 通用循环（key 1）/
 *           fp16 通用循环（key 0）/ fp16 固定 8核x2048（key 0）。
 * fp32 输入读 SAMPLE_DIR/input/{input,x1,x2}.bin（samples/sample.py 生成，
 * seed42 uniform(-10,10)/(-5,5)/(-5,5)，与样例判题一致）；
 * fp16 输入与 f64 golden 由 addcmul_data/gen_data.py 以同一 seed 生成到 SAMPLE_DIR。
 * 输出写回 SAMPLE_DIR 供 samples/sample.py verify（fp32 固定路径 → output/y.bin）
 * 与 addcmul_data/compare_data.py（generic/fp16 对，报 MERE），并在本测试内做
 * rtol=atol=1e-3 的 allclose 断言。
 * tilingData 全字段显式赋值（value=0.5f 与 gen_data.py/sample.py golden 一致）
 * 且声明即整体清零（{} 消除 GmAlloc/栈上未初始化内存与尾填充的不确定性）。
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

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
    uint32_t sign = (h & 0x8000u) << 16;
    int32_t e = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    if (e == 31) {
        float infv = numeric_limits<float>::infinity();
        return sign ? -infv : infv;
    }
    if (e == 0) {
        float sub = mant * 5.9604644775390625e-08f; // 2^-24
        return sign ? -sub : sub;
    }
    return std::ldexp(1.0f + mant / 1024.0f, e - 15) * (sign ? -1.0f : 1.0f);
}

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

namespace {

constexpr size_t kNum = 16384;
constexpr float kValue = 0.5f;

// allclose：|a-g| <= atol + rtol*|g|
static void ExpectAllClose(const vector<double>& actual, const vector<double>& golden,
    const string& tag)
{
    ASSERT_EQ(actual.size(), golden.size());
    const double rtol = 1e-3, atol = 1e-3;
    int64_t bad = 0;
    double worstAbs = 0.0;
    double mereSum = 0.0;
    for (size_t i = 0; i < golden.size(); i++) {
        const double g = golden[i], a = actual[i];
        ASSERT_FALSE(std::isnan(g)) << tag << " golden nan at " << i;
        if (std::isnan(a)) {
            if (bad < 5) {
                cout << "  [" << tag << "] bad[" << bad << "] i=" << i
                     << " actual=nan golden=" << g << endl;
            }
            bad++;
            continue;
        }
        const double err = std::abs(a - g);
        worstAbs = std::max(worstAbs, err);
        mereSum += err / std::max(std::abs(g), 1e-6);
        if (err > atol + rtol * std::abs(g)) {
            if (bad < 5) {
                cout << "  [" << tag << "] bad[" << bad << "] i=" << i
                     << " actual=" << a << " golden=" << g << endl;
            }
            bad++;
        }
    }
    EXPECT_EQ(bad, 0) << tag << " mismatched elements=" << bad;
    cout << "  [" << tag << "] allclose OK, worstAbsErr=" << worstAbs
         << " MERE=" << mereSum / static_cast<double>(golden.size()) << endl;
}

template <typename T>
static vector<double> ReadTensorAsDouble(const string& path)
{
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.good()) << "cannot open " << path;
    vector<T> buf(kNum);
    f.read(reinterpret_cast<char*>(buf.data()), kNum * sizeof(T));
    EXPECT_EQ(static_cast<size_t>(f.gcount()), kNum * sizeof(T)) << "short read " << path;
    vector<double> out(kNum);
    for (size_t i = 0; i < kNum; i++) {
        if constexpr (sizeof(T) == 2) {
            out[i] = static_cast<double>(HalfToFloat(buf[i]));
        } else {
            out[i] = static_cast<double>(buf[i]);
        }
    }
    return out;
}

template <typename T>
static vector<double> GmBufAsDouble(const uint8_t* gm)
{
    vector<T> host(kNum);
    memcpy(host.data(), gm, kNum * sizeof(T));
    vector<double> out(kNum);
    for (size_t i = 0; i < kNum; i++) {
        if constexpr (sizeof(T) == 2) {
            out[i] = static_cast<double>(HalfToFloat(host[i]));
        } else {
            out[i] = static_cast<double>(host[i]);
        }
    }
    return out;
}

// f64 golden → 输出 dtype 截断副本
template <typename T>
static vector<T> ReadGoldenAsDtype(const string& path)
{
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.good()) << "cannot open " << path;
    vector<double> g(kNum);
    f.read(reinterpret_cast<char*>(g.data()), kNum * sizeof(double));
    EXPECT_EQ(static_cast<size_t>(f.gcount()), kNum * sizeof(double)) << "short read " << path;
    vector<T> out(kNum);
    for (size_t i = 0; i < kNum; i++) {
        if constexpr (sizeof(T) == 2) {
            out[i] = FloatToHalf(static_cast<float>(g[i]));
        } else {
            out[i] = static_cast<T>(g[i]);
        }
    }
    return out;
}

// 单次运行：构造三输入 GM + tiling，跑 addcmul<KEY>，返回 y 的 double 视图并落盘
// goldenCopyName/goldenCopy：golden 副本文件名与内容（与输出同 dtype：
// fp32 = golden/y.bin 内容；fp16 = f64 截断 fp16），供 compare_data.py 配对报 MERE
template <uint32_t KEY, typename T>
static vector<double> RunOne(const string& root, const string& inputPrefix, const string& outName,
    const string& goldenCopyName, const vector<T>& goldenCopy, uint32_t numBlocks,
    const AddcmulTilingData& td)
{
    constexpr size_t totalBytes = kNum * sizeof(T);
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(totalBytes);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(totalBytes);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(totalBytes);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(totalBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AddcmulTilingData));

    const string ip = root + "/" + inputPrefix;
    {
        std::ifstream f(ip + "input.bin", std::ios::binary);
        EXPECT_TRUE(f.good()) << "cannot open " << ip + "input.bin" << " (run sample.py/gen_data.py first)";
        f.read(reinterpret_cast<char*>(input), totalBytes);
        EXPECT_EQ(static_cast<size_t>(f.gcount()), totalBytes);
    }
    {
        std::ifstream f(ip + "x1.bin", std::ios::binary);
        EXPECT_TRUE(f.good()) << "cannot open " << ip + "x1.bin";
        f.read(reinterpret_cast<char*>(x1), totalBytes);
        EXPECT_EQ(static_cast<size_t>(f.gcount()), totalBytes);
    }
    {
        std::ifstream f(ip + "x2.bin", std::ios::binary);
        EXPECT_TRUE(f.good()) << "cannot open " << ip + "x2.bin";
        f.read(reinterpret_cast<char*>(x2), totalBytes);
        EXPECT_EQ(static_cast<size_t>(f.gcount()), totalBytes);
    }
    memset(y, 0, totalBytes);
    memcpy(tiling, &td, sizeof(AddcmulTilingData));

    ICPU_SET_TILING_KEY(KEY);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((addcmul<KEY>), numBlocks, input, x1, x2, y, workspace, tiling);

    vector<double> actual = GmBufAsDouble<T>(y);
    {
        vector<T> yHost(kNum);
        memcpy(yHost.data(), y, totalBytes);
        std::ofstream ofs(root + "/" + outName, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(yHost.data()), totalBytes);
    }
    // 同 dtype golden 副本，供 compare_data.py 配对报 MERE
    if (!goldenCopyName.empty() && !goldenCopy.empty()) {
        std::ofstream ofs(root + "/" + goldenCopyName, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(goldenCopy.data()), totalBytes);
    }

    AscendC::GmFree(input);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    return actual;
}

} // namespace

TEST_F(AddcmulKernelTest, test_kernel_fp32)
{
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const string root = std::getenv("SAMPLE_DIR");

    // fp32 golden 用 sample.py 官方产物 golden/y.bin（f64 中间计算，从 f32 输入出发，
    // 与 fp32 通路实际下发的输入一致；float64_golden_addcmul_y.bin 是 fp16 截断输入口径，
    // 供 fp16 通路专用）
    std::ifstream gf(root + "/golden/y.bin", std::ios::binary);
    ASSERT_TRUE(gf.good()) << "cannot open golden/y.bin (run samples/sample.py generate first)";
    vector<float> goldenF(kNum);
    gf.read(reinterpret_cast<char*>(goldenF.data()), kNum * sizeof(float));
    ASSERT_EQ(static_cast<size_t>(gf.gcount()), kNum * sizeof(float));
    vector<double> golden(kNum);
    for (size_t i = 0; i < kNum; i++) {
        golden[i] = static_cast<double>(goldenF[i]);
    }

    // 固定 8核x2048 直线路径（host 对题面 shape 的真实切分）
    AddcmulTilingData tdFixed = AddcmulTilingData{};
    tdFixed.totalNum = kNum;
    tdFixed.blockFactor = 2048;
    tdFixed.ubFactor = 2048;
    tdFixed.value = kValue;
    vector<double> fx = RunOne<1, float>(root, "input/", "output/y.bin",
        "float32_golden_addcmul_fixed.bin", goldenF, 8, tdFixed);
    ExpectAllClose(fx, golden, "fp32-fixed");

    // 通用循环路径：单核跑满 16384，ubFactor=4096（覆盖双缓冲循环推进 + 尾核截断）
    AddcmulTilingData tdGeneric = AddcmulTilingData{};
    tdGeneric.totalNum = kNum;
    tdGeneric.blockFactor = kNum;
    tdGeneric.ubFactor = 4096;
    tdGeneric.value = kValue;
    vector<double> g = RunOne<1, float>(root, "input/", "float32_output_addcmul_generic.bin",
        "float32_golden_addcmul_generic.bin", goldenF, 1, tdGeneric);
    ExpectAllClose(g, golden, "fp32-generic");
}

TEST_F(AddcmulKernelTest, test_kernel_fp16)
{
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const string root = std::getenv("SAMPLE_DIR");

    // fp16 golden：f64 截断到 fp16（gen_data.py 从 fp16 截断输入计算）
    vector<double> golden = ReadTensorAsDouble<uint16_t>(root + "/float16_golden_addcmul_y.bin");
    vector<uint16_t> goldenH = ReadGoldenAsDtype<uint16_t>(root + "/float64_golden_addcmul_y.bin");

    // 通用循环路径：单核跑满 16384，ubFactor=4096（4 tile，覆盖双缓冲 + MTE3_S 复用）
    AddcmulTilingData tdGeneric = AddcmulTilingData{};
    tdGeneric.totalNum = kNum;
    tdGeneric.blockFactor = kNum;
    tdGeneric.ubFactor = 4096;
    tdGeneric.value = kValue;
    vector<double> g = RunOne<0, uint16_t>(root, "float16_input_addcmul_",
        "float16_output_addcmul_generic.bin", "float16_golden_addcmul_generic.bin", goldenH,
        1, tdGeneric);
    ExpectAllClose(g, golden, "fp16-generic");

    // 固定 8核x2048 直线路径
    AddcmulTilingData tdFixed = AddcmulTilingData{};
    tdFixed.totalNum = kNum;
    tdFixed.blockFactor = 2048;
    tdFixed.ubFactor = 2048;
    tdFixed.value = kValue;
    vector<double> fx = RunOne<0, uint16_t>(root, "float16_input_addcmul_",
        "float16_output_addcmul_fixed.bin", "float16_golden_addcmul_fixed.bin", goldenH,
        8, tdFixed);
    ExpectAllClose(fx, golden, "fp16-fixed");
}
