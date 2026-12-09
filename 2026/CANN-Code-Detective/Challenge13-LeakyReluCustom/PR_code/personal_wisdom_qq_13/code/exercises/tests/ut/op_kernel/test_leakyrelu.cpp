/*!
 * \file test_leakyrelu.cpp
 * \brief LeakyReLU kernel UT（wisdom_qq 独立实现）
 *
 * CPU 仿真直跑 float 实例（min → muls → add 分解路径），
 * 输入与 gen_data.py 同源，输出落盘供 compare_data.py 比对。
 */

#include "leakyrelu_tiling.h"
#include "../../../op_kernel/leakyrelu.cpp"

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class LeakyreluSimSuite : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "[LeakyreluUT] kernel sim start" << endl; }
    static void TearDownTestCase() { cout << "[LeakyreluUT] kernel sim done" << endl; }
};

TEST_F(LeakyreluSimSuite, run_float_path)
{
    constexpr size_t kElems = 16384;
    constexpr size_t kBytes = kElems * sizeof(float);
    constexpr float kSlope = 0.2f;  /* 与 gen_data.py 的 golden 计算一致 */

    /* 输入与 gen_data.py 同源：(i%16-8)*0.25 覆盖 [-2.0, 1.75]，正负兼有 */
    vector<float> hostIn(kElems);
    for (size_t i = 0; i < kElems; i++) {
        hostIn[i] = static_cast<float>(static_cast<int>(i % 16) - 8) * 0.25f;
    }
    vector<float> hostOut(kElems, 0.0f);

    uint8_t* gIn = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gOut = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gWs = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* gTd = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LeakyreluTilingData)));
    memcpy(gIn, hostIn.data(), kBytes);

    LeakyreluTilingData* td = reinterpret_cast<LeakyreluTilingData*>(gTd);
    td->numElems = kElems;
    td->coreSpan = kElems;   /* 单核窗口 = 全量（numBlocks=1） */
    td->tileSpan = 2048;     /* 匹配 CPU 仿真 UB 预算 */
    td->slope = kSlope;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((leakyrelu<float>), 1, gIn, gOut, gWs, gTd);

    memcpy(hostOut.data(), gOut, kBytes);
    {
        ofstream ofs("float32_output_leakyrelu_0.bin", ios::binary);
        ofs.write(reinterpret_cast<const char*>(hostOut.data()), kBytes);
    }

    AscendC::GmFree(gIn);
    AscendC::GmFree(gOut);
    AscendC::GmFree(gWs);
    AscendC::GmFree(gTd);
}
