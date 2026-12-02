/*!
 * \file test_leakyrelu.cpp
 * \brief Leakyrelu 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 *
 * tilingData 按实际 tiling 构造：每个用例的 blockDim / blockFactor / ubFactor 都按 op_host/leakyrelu_tiling.cpp
 * 的 tiling 逻辑推导（过程见 kTilingCases 的注释），与 op_host UT（test_leakyrelu_tiling.cpp）印证过的值一致。
 * 每个用例跑完 kernel 后，在测试内与 host 侧参考实现逐元素比对（x > 0 取 x，否则取 slope * x）。
 */

#include "leakyrelu_tiling.h"
#include "../../../op_kernel/leakyrelu.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <string>
#include <type_traits>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

// IEEE-754 binary16 -> binary32（精确）
static float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;  // ±0
        } else {
            // 次正规：值为 mant * 2^-24。设 mant 最高位在第 p 位，把最高点左移到第 10 位共需 e = 10 - p 次，
            // 左规后为 1.xxx * 2^(p - 24)，对应 float 的阶码 127 + p - 24 = 103 + p = 113 - e
            uint32_t m = mant;
            int32_t e = 0;
            do {
                m <<= 1;
                e++;
            } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(113 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);  // inf / nan
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// binary32 -> binary16，就近偶数舍入（与 numpy 的 float16 量化、向量指令的舍入一致）
static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    uint32_t expBits = (bits >> 23) & 0xffu;
    uint32_t mant = bits & 0x7fffffu;
    int32_t exp = static_cast<int32_t>(expBits) - 127 + 15;
    if (expBits == 0xffu) {
        return sign | 0x7c00u | (mant != 0 ? 0x200u : 0);  // inf / nan
    }
    if (exp >= 31) {
        return sign | 0x7c00u;  // 溢出 -> inf
    }
    if (exp <= 0) {
        // 落到次正规/0：以 2^-24 为单位右移，带就近偶数舍入
        if (exp < -10) {
            return sign;  // 不足最小次正规的一半
        }
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t ret = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (ret & 1u) != 0)) {
            ret += 1;
        }
        return sign | static_cast<uint16_t>(ret);
    }
    uint32_t ret = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (ret & 1u) != 0)) {
        ret += 1;  // 进位到下一个指数时编码依然正确
    }
    return sign | static_cast<uint16_t>(ret);
}

// 元素的存取统一走位模式，不依赖 half 类型的隐式转换
template <typename T>
static float UtLoad(const vector<uint8_t>& buf, size_t i) {
    if constexpr (std::is_same<T, float>::value) {
        float v;
        memcpy(&v, buf.data() + i * sizeof(float), sizeof(float));
        return v;
    } else {
        uint16_t h;
        memcpy(&h, buf.data() + i * sizeof(uint16_t), sizeof(uint16_t));
        return HalfToFloat(h);
    }
}

template <typename T>
static void UtStore(vector<uint8_t>& buf, size_t i, float v) {
    if constexpr (std::is_same<T, float>::value) {
        memcpy(buf.data() + i * sizeof(float), &v, sizeof(float));
    } else {
        uint16_t h = FloatToHalf(v);
        memcpy(buf.data() + i * sizeof(uint16_t), &h, sizeof(uint16_t));
    }
}

// 确定性伪随机数（LCG，高 24 位），保证用例可复现
static float LcgUnit(uint64_t& state) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>(state >> 40) * (1.0f / 16777216.0f);  // [0, 1)
}

// 生成 n 个输入：均匀分布于 [-8, 8)，其中 1/4 的位置换成 ±2^k 的极小数/较大数
// （float: k ∈ [-30, 10]，half: k ∈ [-24, 12]，含最小次正规；slope = 10 时 half 也不溢出），
// 开头再放一组两个 dtype 都能精确表示的特殊值（负数、0、-0、正数）
template <typename T>
static vector<uint8_t> MakeInput(size_t n, uint64_t seed, float singleValue) {
    vector<uint8_t> buf(n * sizeof(T));
    if (n == 1) {
        UtStore<T>(buf, 0, singleValue);  // 单元素用例由用例指定正/负点
        return buf;
    }
    uint64_t state = seed;
    const float specials[] = {-1.5f, 1.5f, 0.0f, -0.0f, 4.0f, -4.0f, 3.140625f, -2.71875f};
    const int kMin = std::is_same<T, float>::value ? -30 : -24;
    const int kMax = std::is_same<T, float>::value ? 10 : 12;
    for (size_t i = 0; i < n; i++) {
        float v = LcgUnit(state) * 16.0f - 8.0f;
        if (i % 4 == 3) {
            int k = kMin + static_cast<int>(LcgUnit(state) * static_cast<float>(kMax - kMin + 1));
            v = std::ldexp((i % 8 == 3) ? -1.0f : 1.0f, k);
        }
        UtStore<T>(buf, i, v);
    }
    for (size_t i = 0; i < n && i < sizeof(specials) / sizeof(specials[0]); i++) {
        UtStore<T>(buf, i, specials[i]);
    }
    return buf;
}

// host 侧参考：x > 0 取 x，否则取 slope * x。斜率先量化成 T（kernel 里斜率张量是 (T)negativeSlope）；
// half 的乘积在 float 里算（两个 half 的乘积在 float 中是精确的），再就近偶数舍入回 half
template <typename T>
static float Reference(float x, float slope) {
    float s = slope;
    if constexpr (!std::is_same<T, float>::value) {
        s = HalfToFloat(FloatToHalf(slope));
    }
    return x > 0.0f ? x : s * x;
}

// e 所在量级的 1 ulp（float: 2^(e-23)，half: 2^(e-10)；下限为最小次正规）
template <typename T>
static float UlpOf(float e) {
    const float minSub = std::is_same<T, float>::value ? 1.4012985e-45f : 5.9604645e-08f;
    if (e == 0.0f) {
        return minSub;
    }
    int exp2 = 0;
    std::frexp(std::fabs(e), &exp2);  // |e| = m * 2^exp2，m ∈ [0.5, 1)
    const int mantBits = std::is_same<T, float>::value ? 23 : 10;
    float ulp = std::ldexp(1.0f, exp2 - 1 - mantBits);
    return ulp < minSub ? minSub : ulp;
}

// 跑 kernel：x 为输入字节，y 为输出字节；y 的末尾放哨兵，检查 kernel 没有越界写
template <typename T>
static void RunKernel(const vector<uint8_t>& x, const LeakyreluTilingData& tilingData, uint32_t blockDim,
                      vector<uint8_t>& y) {
    const size_t bytes = x.size();
    const size_t kGuard = 64;
    y.assign(bytes, 0);
    uint8_t* gx = static_cast<uint8_t*>(AscendC::GmAlloc(bytes));
    uint8_t* gy = static_cast<uint8_t*>(AscendC::GmAlloc(bytes + kGuard));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LeakyreluTilingData)));
    ASSERT_NE(gx, nullptr);
    ASSERT_NE(gy, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    memset(workspace, 0, 32);
    memset(gy, 0xCD, bytes + kGuard);
    memcpy(gx, x.data(), bytes);
    // tilingData 整体写入（带默认值），字段：totalNum / blockFactor / ubFactor / negativeSlope
    memcpy(tiling, &tilingData, sizeof(LeakyreluTilingData));

    // tilingKey 与 op_host/leakyrelu_tiling.cpp 的 SetTilingKey 一致：float16 -> 0（half kernel），float -> 1
    constexpr bool kIsFloat = std::is_same<T, float>::value;
    ICPU_SET_TILING_KEY(kIsFloat ? 1 : 0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if constexpr (kIsFloat) {
        ICPU_RUN_KF((leakyrelu<1>), blockDim, gx, gy, workspace, tiling);
    } else {
        ICPU_RUN_KF((leakyrelu<0>), blockDim, gx, gy, workspace, tiling);
    }

    vector<uint8_t> guard(kGuard, 0xCD);
    const bool guardOk = memcmp(gy + bytes, guard.data(), kGuard) == 0;
    memcpy(y.data(), gy, bytes);
    AscendC::GmFree(gx);
    AscendC::GmFree(gy);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    EXPECT_TRUE(guardOk) << "kernel 写到了 y 末尾之后";
}

// 逐元素比对。容差 1 ulp：只吸收 CPU 模拟器在 half 舍入/次正规上的实现差异；
// max/min 取错分支的相对误差是 |slope - 1|（slope = 2 时为 100%），远大于 1 ulp
template <typename T>
static void ExpectLeakyRelu(const vector<uint8_t>& x, const vector<uint8_t>& y, float slope, const string& tag) {
    ASSERT_EQ(x.size() % sizeof(T), 0u);
    ASSERT_EQ(y.size(), x.size());
    const size_t n = x.size() / sizeof(T);
    size_t bad = 0;
    size_t bitDiff = 0;
    for (size_t i = 0; i < n; i++) {
        const float xv = UtLoad<T>(x, i);
        const float yv = UtLoad<T>(y, i);
        const float ref = Reference<T>(xv, slope);
        if (yv == ref) {
            continue;
        }
        bitDiff++;
        if (std::fabs(yv - ref) > UlpOf<T>(ref)) {
            bad++;
            if (bad <= 3) {
                ADD_FAILURE() << tag << ": 第 " << i << " 个元素 x=" << xv << " slope=" << slope
                              << " 期望 " << ref << " 实际 " << yv;
            }
        }
    }
    cout << "[kernel UT] " << tag << " n=" << n << " slope=" << slope << " mismatch=" << bad
         << " bitdiff=" << bitDiff << endl;
    EXPECT_EQ(bad, 0u) << tag << ": 与参考实现不一致的元素个数";
}

// kernel 用例的 tiling 取值，按 op_host/leakyrelu_tiling.cpp 推导（ubSize 取真机的 192KB，
// maxUbElems = 196608 / 28 = 7021；usedCore = totalNum < 2 ? totalNum : 2；blockFactor 向下对齐到 8 个元素，
// ubFactor = min(blockFactor, maxUbElems) 再 min 2048 再向下对齐到 32 个元素，<= 0 时取 32）：
struct KernelTilingCase {
    const char* name;
    int64_t totalNum;
    uint32_t blockDim;   // = SetBlockDim(usedCore)
    int64_t blockFactor;
    int64_t ubFactor;
    float singleValue;   // totalNum == 1 时的输入值
};
static const KernelTilingCase kTilingCases[] = {
    // (8, 2048)：blockFactor = 16384 / 2 = 8192，ubFactor = min(8192, 7021) -> 2048；每核 4 轮整循环，无尾块
    {"8x2048", 16384, 2, 8192, 2048, 0.0f},
    // 16383：blockFactor = 8191 -> 8184。核 0 长 8184 = 3 轮 + 尾块 2040；核 1 长 8199 = 3 轮 + 尾块 2055
    //（float 时两个尾块是 8160B / 8220B，后者不是 32B 的倍数，走 DataCopyPad）
    {"16383", 16383, 2, 8184, 2048, 0.0f},
    // 2049：blockFactor = 1024，ubFactor = 1024。核 0 一轮；核 1 长 1025 = 一轮 + 尾块 1 个元素
    {"2049", 2049, 2, 1024, 1024, 0.0f},
    // 65537：blockFactor = 32768，ubFactor = min(32768, 7021) -> 2048。核 1 长 32769 = 16 轮 + 尾块 1 个元素
    {"65537", 65537, 2, 32768, 2048, 0.0f},
    // (2, 3, 5, 7)：blockFactor = 105 -> 104，ubFactor = 104 -> 96。核 0 长 104 = 一轮 + 尾块 8；核 1 长 106 = 一轮 + 尾块 10
    {"2x3x5x7", 210, 2, 104, 96, 0.0f},
    // 16：blockFactor = 8，ubFactor 对齐后为 0 -> 取 32；kernel 里 ubLength 再夹到每核长度 8
    {"16", 16, 2, 8, 32, 0.0f},
    // 1：blockFactor 对齐后为 0 -> blockFactor = 1、usedCore = 1；ubFactor 取 32。分负点、正点各跑一次
    {"1_neg", 1, 1, 1, 32, -1.5f},
    {"1_pos", 1, 1, 1, 32, 1.5f},
};

static const float kSlopesLe1[] = {0.0f, 0.01f, 0.5f, 1.0f, -0.5f};  // slope <= 1：kernel 走 Max 分支
static const float kSlopesGt1[] = {1.5f, 2.0f, 10.0f};               // slope > 1：kernel 必须走 Min 分支

template <typename T>
static void RunSlopeMatrix(const char* dtypeName, const float* slopes, size_t slopeNum) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 2, "unexpected element size");
    for (size_t c = 0; c < sizeof(kTilingCases) / sizeof(kTilingCases[0]); c++) {
        const KernelTilingCase& tc = kTilingCases[c];
        for (size_t s = 0; s < slopeNum; s++) {
            const float slope = slopes[s];
            LeakyreluTilingData tilingData {};
            tilingData.totalNum = tc.totalNum;
            tilingData.blockFactor = tc.blockFactor;
            tilingData.ubFactor = tc.ubFactor;
            tilingData.negativeSlope = slope;
            const string tag = string(dtypeName) + " shape=" + tc.name;
            SCOPED_TRACE(tag + " slope=" + to_string(slope));
            vector<uint8_t> x = MakeInput<T>(static_cast<size_t>(tc.totalNum), 1000 * c + s + 1, tc.singleValue);
            vector<uint8_t> y;
            RunKernel<T>(x, tilingData, tc.blockDim, y);
            ExpectLeakyRelu<T>(x, y, slope, tag);
        }
    }
}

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

// samples/sample.py 生成的首点数据（float32 (8, 2048)，negative_slope = 0.01，见 samples/case.json）：
// tiling 与 op_host 对该形状给出的完全一致（2 核、blockFactor = 8192、ubFactor = 2048），
// 结果除测试内比对外，再写 output/y.bin 交给 samples/sample.py verify
TEST_F(LeakyreluKernelTest, test_sample_float32_8x2048)
{
    constexpr size_t size = 16384;
    constexpr size_t xByteSize = size * sizeof(float);
    constexpr size_t yByteSize = size * sizeof(float);
    std::vector<uint8_t> xHost(xByteSize);

    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    { std::ifstream f(root + "/input/x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(xHost.data()), 65536); ASSERT_EQ(f.gcount(), 65536); }

    // 与 op_host/leakyrelu_tiling.cpp 对 (8, 2048) 的 tiling 一致（见 op_host UT 的 leakyrelu_float_8x2048_slope0.01）：
    // totalNum = 16384，blockDim = 2，blockFactor = 16384 / 2 = 8192，ubFactor = 2048，negativeSlope = 0.01
    LeakyreluTilingData tilingData {};
    tilingData.totalNum = size;
    tilingData.blockFactor = 8192;
    tilingData.ubFactor = 2048;
    tilingData.negativeSlope = 0.01f;

    std::vector<uint8_t> yHost;
    RunKernel<float>(xHost, tilingData, 2, yHost);
    ASSERT_EQ(yHost.size(), yByteSize);

    ExpectLeakyRelu<float>(xHost, yHost, 0.01f, "sample shape=8x2048");

    // 将 output 数据保存到 bin 文件供 samples/sample.py verify 比对
    { std::ofstream _ofs((root + "/output/y.bin"), std::ios::binary); ASSERT_TRUE(_ofs.good()); _ofs.write(reinterpret_cast<const char*>(yHost.data()), yByteSize); }
}

TEST_F(LeakyreluKernelTest, test_slope_le_1_float)
{
    RunSlopeMatrix<float>("float", kSlopesLe1, sizeof(kSlopesLe1) / sizeof(kSlopesLe1[0]));
}

TEST_F(LeakyreluKernelTest, test_slope_le_1_float16)
{
    RunSlopeMatrix<half>("float16", kSlopesLe1, sizeof(kSlopesLe1) / sizeof(kSlopesLe1[0]));
}

TEST_F(LeakyreluKernelTest, test_slope_gt_1_float)
{
    RunSlopeMatrix<float>("float", kSlopesGt1, sizeof(kSlopesGt1) / sizeof(kSlopesGt1[0]));
}

TEST_F(LeakyreluKernelTest, test_slope_gt_1_float16)
{
    RunSlopeMatrix<half>("float16", kSlopesGt1, sizeof(kSlopesGt1) / sizeof(kSlopesGt1[0]));
}
