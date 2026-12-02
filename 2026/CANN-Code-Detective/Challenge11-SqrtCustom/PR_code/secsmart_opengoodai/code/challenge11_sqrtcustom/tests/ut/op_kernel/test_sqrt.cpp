/*!
 * \file test_sqrt.cpp
 * \brief Sqrt 算子 kernel UT 测试（CPU 模拟器）
 *
 * 独立运行，直接构造 tilingData，不依赖 op_host UT。
 * 各用例的 blockDim 和 tilingData 与 op_host/sqrt_tiling.cpp 对相同 shape/dtype 的输出一致
 * （平台参数 coreNum=64、ubSize=262144，期望值同 test_sqrt_tiling.cpp）。
 * 输入是 gen_data.py 生成的 bin（目录由 run.sh 通过 DATA_DIR 传入），输出 bin 写到当前目录，
 * 再由 compare_data.py 与 golden 比对。用例内同时用 std::sqrt 逐元素校验，
 * 这样模拟器子进程异常退出（如 UB 越界）时用例会失败，而不是被误判为通过。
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
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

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
    const char* name;      // 用例名，也是数据文件名后缀：<dtype>_{input,golden,output}_sqrt_<name>.bin
    bool isFp16;           // false: float32 / tilingKey=1；true: float16 / tilingKey=0
    size_t totalNum;       // 总元素数
    int64_t blockFactor;   // 以下三项与 op_host tiling 的输出相同
    int64_t ubFactor;
    uint32_t blockDim;
};

// 期望 tiling 的推导（coreNum=64、ubSize=262144，与 test_sqrt_tiling.cpp 相同）：
//   usedCore    = totalNum < 32768 ? 16 : 20
//   alignEle    = 32B / sizeof(dtype)，fp32 为 8、fp16 为 16
//   blockFactor = totalNum / usedCore 向下对齐到 alignEle；结果为 0 时退化为单核 blockFactor = totalNum
//   ubFactor    = min(blockFactor, ubSize / (sizeof(dtype) * 4)) 向下对齐到 alignEle
const KernelCase kCases[] = {
    // 16384 / 16 = 1024，两种 dtype 下都已是 32B 对齐
    {"fp32_8x2048", false, 16384, 1024, 1024, 16},
    {"fp16_8x2048", true, 16384, 1024, 1024, 16},
    // 1000 / 16 = 62：fp32 对齐到 56，尾核 1000 - 56 * 15 = 160 = 2 * 56 + 48
    {"fp32_1000", false, 1000, 56, 56, 16},
    // fp16 对齐到 48，尾核 1000 - 48 * 15 = 280 = 5 * 48 + 40，尾块 80B 不是 32B 对齐（走 DataCopyPad）
    {"fp16_1000", true, 1000, 48, 48, 16},
    // 100 / 16 = 6，按 16 对齐后为 0，退化为单核；ubFactor=100 对齐到 96，尾块 4 个元素（8B）走 DataCopyPad
    {"fp16_100", true, 100, 100, 96, 1},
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

} // namespace

class SqrtKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "SqrtKernelTest SetUp" << endl;
        ASSERT_NE(getenv("DATA_DIR"), nullptr) << "DATA_DIR 未设置，请通过 tests/ut/run.sh 运行 UT";
    }
    static void TearDownTestCase()
    {
        cout << "SqrtKernelTest TearDown" << endl;
    }
};

static void RunCase(const KernelCase &c)
{
    const string dtype = c.isFp16 ? "float16" : "float32";
    const size_t elemSize = c.isFp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t byteSize = c.totalNum * elemSize;
    const string dataDir = getenv("DATA_DIR");

    // 输入数据由 gen_data.py 生成
    vector<uint8_t> xHost(byteSize);
    {
        ifstream f(dataDir + "/" + dtype + "_input_sqrt_" + c.name + ".bin", ios::binary);
        ASSERT_TRUE(f.good()) << "无法打开输入数据文件: " << dataDir << "/" << dtype << "_input_sqrt_" << c.name
                              << ".bin";
        f.read(reinterpret_cast<char*>(xHost.data()), static_cast<streamsize>(byteSize));
        ASSERT_EQ(f.gcount(), static_cast<streamsize>(byteSize));
    }
    vector<uint8_t> yHost(byteSize, 0);

    GmBuffers gm;
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SqrtTilingData));
    gm.ptrs = {x, y, workspace, tiling};
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(tiling, nullptr);
    memset(tiling, 0, sizeof(SqrtTilingData));
    memcpy(x, xHost.data(), byteSize);

    // tilingData 与 op_host/sqrt_tiling.cpp 的输出一致；fp32 走 tilingKey=1，fp16 走 tilingKey=0
    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);
    tilingData->totalNum = static_cast<int64_t>(c.totalNum);
    tilingData->blockFactor = c.blockFactor;
    tilingData->ubFactor = c.ubFactor;

    ICPU_SET_TILING_KEY(c.isFp16 ? 0 : 1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (c.isFp16) {
        ICPU_RUN_KF((sqrt<0>), c.blockDim, x, y, workspace, tiling);
    } else {
        ICPU_RUN_KF((sqrt<1>), c.blockDim, x, y, workspace, tiling);
    }

    // 输出保存到当前目录，run.sh 会拷到数据目录交给 compare_data.py 比对
    memcpy(yHost.data(), y, byteSize);
    {
        ofstream ofs(dtype + "_output_sqrt_" + c.name + ".bin", ios::binary);
        ASSERT_TRUE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(yHost.data()), static_cast<streamsize>(byteSize));
    }

    // 逐元素校验，容差取 2 ulp 左右（fp32 为 2^-22，fp16 为 2^-9）
    const double relTol = c.isFp16 ? 0.002 : 2.4e-7;
    size_t bad = 0;
    for (size_t i = 0; i < c.totalNum; ++i) {
        double expect = 0.0;
        double actual = 0.0;
        if (c.isFp16) {
            uint16_t in = 0;
            uint16_t out = 0;
            memcpy(&in, xHost.data() + i * sizeof(uint16_t), sizeof(in));
            memcpy(&out, yHost.data() + i * sizeof(uint16_t), sizeof(out));
            expect = sqrt(static_cast<double>(HalfToFloat(in)));
            actual = HalfToFloat(out);
        } else {
            float in = 0.0f;
            float out = 0.0f;
            memcpy(&in, xHost.data() + i * sizeof(float), sizeof(in));
            memcpy(&out, yHost.data() + i * sizeof(float), sizeof(out));
            expect = sqrt(static_cast<double>(in));
            actual = out;
        }
        if (fabs(actual - expect) > relTol * expect) {
            if (bad < 5) {
                cout << "[MISMATCH] " << c.name << " idx=" << i << " got=" << actual << " expect=" << expect << endl;
            }
            bad++;
        }
    }
    EXPECT_EQ(bad, static_cast<size_t>(0)) << c.name << ": " << bad << "/" << c.totalNum << " 个元素不符";
}

#define RUN_SQRT_CASE(caseName)                         \
    do {                                                \
        const KernelCase* c = FindCase(caseName);       \
        ASSERT_NE(c, nullptr) << caseName;              \
        RunCase(*c);                                    \
    } while (0)

TEST_F(SqrtKernelTest, test_kernel_run)
{
    RUN_SQRT_CASE("fp32_8x2048");
}

TEST_F(SqrtKernelTest, test_kernel_fp32_tail)
{
    RUN_SQRT_CASE("fp32_1000");
}

TEST_F(SqrtKernelTest, test_kernel_fp16_8x2048)
{
    RUN_SQRT_CASE("fp16_8x2048");
}

TEST_F(SqrtKernelTest, test_kernel_fp16_tail)
{
    RUN_SQRT_CASE("fp16_1000");
}

TEST_F(SqrtKernelTest, test_kernel_fp16_single_core)
{
    RUN_SQRT_CASE("fp16_100");
}
