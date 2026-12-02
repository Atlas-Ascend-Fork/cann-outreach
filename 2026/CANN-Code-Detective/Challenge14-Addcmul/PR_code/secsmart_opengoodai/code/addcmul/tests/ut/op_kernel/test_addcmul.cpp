/*!
 * \file test_addcmul.cpp
 * \brief Addcmul 算子 kernel UT 测试（CPU 模拟器）
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 各用例的 blockDim、tilingData（含属性 value）与 op_host/addcmul_tiling.cpp 对相同 shape/dtype/value 的输出一致
 * （平台参数 coreNum=64、ubSize=262144，期望值同 test_addcmul_tiling.cpp）。
 * fp32_8x2048 用例读取 samples/sample.py generate 生成的数据（目录由 run.sh 通过 SAMPLE_DIR 传入），
 * 输出写到 SAMPLE_DIR/output/y.bin，由 samples/sample.py verify 比对；其余用例的数据在用例内生成。
 * 每个用例都会逐元素与 input + value * x1 * x2 比对，
 * 这样模拟器子进程异常退出（如 UB 越界）时用例会失败，而不是被误判为通过。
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
#include <string>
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

// fp16 位模式转 float，仅用于 host 侧计算参考值
static float HalfToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // 非规格化数
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

namespace {

struct KernelCase {
    const char* name;
    bool isFp16;           // false: float32 / tilingKey=1；true: float16 / tilingKey=0
    size_t totalNum;       // 总元素数
    int64_t blockFactor;   // 以下三项与 op_host tiling 的输出相同
    int64_t ubFactor;
    uint32_t blockDim;
    float value;           // 属性 value，经 tilingData 下发
    bool fromSample;       // true: 数据来自 samples/sample.py，输出写 SAMPLE_DIR/output/y.bin
};

// 期望 tiling 的推导（coreNum=64、ubSize=262144，与 test_addcmul_tiling.cpp 相同）：
//   usedCore    = totalNum < 32768 ? 16 : 20
//   blockFactor = totalNum / usedCore 向下对齐到 8 个元素（两种 dtype 相同）；结果为 0 时退化为单核 blockFactor = totalNum
//   ubFactor    = min(blockFactor, ubSize / (4 * (4 * 2 + 2))) 即上限 6553，向下对齐到 32 个元素
const KernelCase kCases[] = {
    // samples/case.json 的首点用例：16384 / 16 = 1024
    {"fp32_8x2048", false, 16384, 1024, 1024, 16, 0.5f, true},
    {"fp16_8x2048", true, 16384, 1024, 1024, 16, 0.5f, false},
    // 1000 / 16 = 62，对齐到 56；ubFactor = 56 对齐到 32。每核 56 = 32 + 24，尾核 160 = 5 * 32；
    // fp16 尾块 24 个元素（48B）不是 32B 对齐，走 DataCopyPad
    {"fp16_1000", true, 1000, 56, 32, 16, 0.5f, false},
    // 100 / 16 = 6，按 8 对齐后为 0，退化为单核；ubFactor = 100 对齐到 96，尾块 4 个元素（8B）走 DataCopyPad
    {"fp16_100", true, 100, 100, 96, 1, 0.5f, false},
    // 大块用 20 核：65536 / 20 = 3276，对齐到 3272；ubFactor = 3272 对齐到 3264，
    // 每核 3272 = 3264 + 8，尾核 65536 - 3272 * 19 = 3368 = 3264 + 104
    {"fp32_65536", false, 65536, 3272, 3264, 20, 0.5f, false},
    // 属性 value 取缺省值 1.0 与负数 -2.5
    {"fp32_8x2048_value1", false, 16384, 1024, 1024, 16, 1.0f, false},
    {"fp32_8x2048_value_neg", false, 16384, 1024, 1024, 16, -2.5f, false},
};

const KernelCase* FindCase(const char* name)
{
    for (const KernelCase& c : kCases) {
        if (strcmp(c.name, name) == 0) {
            return &c;
        }
    }
    return nullptr;
}

struct GmBuffers {
    ~GmBuffers()
    {
        for (uint8_t* p : ptrs) {
            AscendC::GmFree(p);
        }
    }
    std::vector<uint8_t*> ptrs;
};

// xorshift32，固定种子，保证每次运行的数据一致
static uint32_t NextRand(uint32_t &state)
{
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// 取高 24 位映射到 [lo, hi)
static float NextUniform(uint32_t &state, float lo, float hi)
{
    return lo + (hi - lo) * (static_cast<float>(NextRand(state) >> 8) / 16777216.0f);
}

} // namespace

class AddcmulKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "AddcmulKernelTest SetUp" << endl;
        ASSERT_NE(getenv("SAMPLE_DIR"), nullptr) << "SAMPLE_DIR 未设置，请通过 tests/ut/run.sh 运行 UT";
    }
    static void TearDownTestCase()
    {
        cout << "AddcmulKernelTest TearDown" << endl;
    }
};

static void ReadFile(const std::string &path, uint8_t *dst, size_t size)
{
    ifstream f(path, ios::binary);
    ASSERT_TRUE(f.good()) << "无法打开数据文件: " << path;
    f.read(reinterpret_cast<char*>(dst), static_cast<streamsize>(size));
    ASSERT_EQ(f.gcount(), static_cast<streamsize>(size)) << path;
}

static void RunCase(const KernelCase &c)
{
    const size_t elemSize = c.isFp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t byteSize = c.totalNum * elemSize;
    vector<uint8_t> inputHost(byteSize);
    vector<uint8_t> x1Host(byteSize);
    vector<uint8_t> x2Host(byteSize);
    vector<uint8_t> yHost(byteSize, 0);

    if (c.fromSample) {
        // 输入来自 samples/sample.py generate
        const string root = getenv("SAMPLE_DIR");
        ReadFile(root + "/input/input.bin", inputHost.data(), byteSize);
        ReadFile(root + "/input/x1.bin", x1Host.data(), byteSize);
        ReadFile(root + "/input/x2.bin", x2Host.data(), byteSize);
    } else {
        // 输入在用例内生成，量级与 samples/case.json 一致：input 在 [-10, 10)，x1、x2 在 [-5, 5)
        uint32_t state = 20241120;
        for (size_t i = 0; i < c.totalNum; ++i) {
            float v[3] = {NextUniform(state, -10.0f, 10.0f), NextUniform(state, -5.0f, 5.0f),
                          NextUniform(state, -5.0f, 5.0f)};
            for (int k = 0; k < 3; ++k) {
                uint8_t* dst[3] = {inputHost.data(), x1Host.data(), x2Host.data()};
                if (c.isFp16) {
                    uint16_t h = FloatToHalf(v[k]);
                    memcpy(dst[k] + i * sizeof(uint16_t), &h, sizeof(h));
                } else {
                    memcpy(dst[k] + i * sizeof(float), &v[k], sizeof(v[k]));
                }
            }
        }
    }

    GmBuffers gm;
    uint8_t* input = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AddcmulTilingData));
    gm.ptrs = {input, x1, x2, y, workspace, tiling};
    ASSERT_NE(input, nullptr);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    memset(tiling, 0, sizeof(AddcmulTilingData));
    memcpy(input, inputHost.data(), byteSize);
    memcpy(x1, x1Host.data(), byteSize);
    memcpy(x2, x2Host.data(), byteSize);

    // tilingData 与 op_host/addcmul_tiling.cpp 的输出一致，value 为属性值；fp32 走 tilingKey=1，fp16 走 tilingKey=0
    AddcmulTilingData* tilingData = reinterpret_cast<AddcmulTilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(c.totalNum);
    tilingData->blockFactor = c.blockFactor;
    tilingData->ubFactor = c.ubFactor;
    tilingData->value = c.value;

    ICPU_SET_TILING_KEY(c.isFp16 ? 0 : 1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (c.isFp16) {
        ICPU_RUN_KF((addcmul<0>), c.blockDim, input, x1, x2, y, workspace, tiling);
    } else {
        ICPU_RUN_KF((addcmul<1>), c.blockDim, input, x1, x2, y, workspace, tiling);
    }

    // 输出数据保存到 bin 文件，供 samples/sample.py verify 比对
    memcpy(yHost.data(), y, byteSize);
    if (c.fromSample) {
        const string root = getenv("SAMPLE_DIR");
        ofstream ofs(root + "/output/y.bin", ios::binary);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(yHost.data()), static_cast<streamsize>(byteSize));
    }

    // 逐元素校验 y = input + value * x1 * x2（double 参考）。kernel 是三条指令各舍入一次，
    // 容差按各项量级之和的 2 ulp 左右取（fp32 为 2^-22，fp16 为 2^-8）
    const double tolScale = c.isFp16 ? 0.004 : 2.4e-7;
    size_t bad = 0;
    for (size_t i = 0; i < c.totalNum; ++i) {
        double v[3];
        for (int k = 0; k < 3; ++k) {
            const uint8_t* src[3] = {inputHost.data(), x1Host.data(), x2Host.data()};
            if (c.isFp16) {
                uint16_t h = 0;
                memcpy(&h, src[k] + i * sizeof(uint16_t), sizeof(h));
                v[k] = HalfToFloat(h);
            } else {
                float f = 0.0f;
                memcpy(&f, src[k] + i * sizeof(float), sizeof(f));
                v[k] = f;
            }
        }
        const double term = static_cast<double>(c.value) * v[1] * v[2];
        const double expect = v[0] + term;
        double actual = 0.0;
        if (c.isFp16) {
            uint16_t h = 0;
            memcpy(&h, yHost.data() + i * sizeof(uint16_t), sizeof(h));
            actual = HalfToFloat(h);
        } else {
            float f = 0.0f;
            memcpy(&f, yHost.data() + i * sizeof(float), sizeof(f));
            actual = f;
        }
        if (fabs(actual - expect) > tolScale * (fabs(v[0]) + fabs(term))) {
            if (bad < 5) {
                cout << "[MISMATCH] " << c.name << " idx=" << i << " got=" << actual << " expect=" << expect << endl;
            }
            bad++;
        }
    }
    EXPECT_EQ(bad, static_cast<size_t>(0)) << c.name << ": " << bad << "/" << c.totalNum << " 个元素不符";
}

#define RUN_ADDCMUL_CASE(caseName)                      \
    do {                                                \
        const KernelCase* c = FindCase(caseName);       \
        ASSERT_NE(c, nullptr) << caseName;              \
        RunCase(*c);                                    \
    } while (0)

TEST_F(AddcmulKernelTest, test_kernel_run)
{
    RUN_ADDCMUL_CASE("fp32_8x2048");
}

TEST_F(AddcmulKernelTest, test_kernel_fp32_65536)
{
    RUN_ADDCMUL_CASE("fp32_65536");
}

TEST_F(AddcmulKernelTest, test_kernel_value)
{
    RUN_ADDCMUL_CASE("fp32_8x2048_value1");
    RUN_ADDCMUL_CASE("fp32_8x2048_value_neg");
}

TEST_F(AddcmulKernelTest, test_kernel_fp16_8x2048)
{
    RUN_ADDCMUL_CASE("fp16_8x2048");
}

TEST_F(AddcmulKernelTest, test_kernel_fp16_tail)
{
    RUN_ADDCMUL_CASE("fp16_1000");
}

TEST_F(AddcmulKernelTest, test_kernel_fp16_single_core)
{
    RUN_ADDCMUL_CASE("fp16_100");
}
