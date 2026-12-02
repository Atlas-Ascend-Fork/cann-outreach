/*!
 * \file test_sqrt.cpp
 * \brief Sqrt kernel UT（wisdom_qq 独立实现）
 *
 * CPU 仿真直跑 float 实例：自建 tilingData（窗口=全量、tile=2048），
 * 输入与 gen_data.py 同源，输出落盘供 compare_data.py 比对。
 */

#include "sqrt_tiling.h"
#include "../../../op_kernel/sqrt.cpp"

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class SqrtSimSuite : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "[SqrtUT] kernel sim start" << endl; }
    static void TearDownTestCase() { cout << "[SqrtUT] kernel sim done" << endl; }
};

TEST_F(SqrtSimSuite, run_float_path)
{
    constexpr size_t kElems = 16384;
    constexpr size_t kBytes = kElems * sizeof(float);

    /* 输入与 gen_data.py 的 float32 用例同源：0.25 起步、步进 0.125 的周期序列 */
    vector<float> hostIn(kElems);
    for (size_t i = 0; i < kElems; i++) {
        hostIn[i] = 0.25f + static_cast<float>(i % 32) * 0.125f;
    }
    vector<float> hostOut(kElems, 0.0f);

    uint8_t* gIn = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gOut = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gWs = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* gTd = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SqrtTilingData)));
    memcpy(gIn, hostIn.data(), kBytes);

    /* 字段与 op_kernel/sqrt_tiling_data.h / op_host/sqrt_tiling.cpp 保持一致；
       tileSpan 取 2048，匹配 CPU 仿真的 UB 预算 */
    SqrtTilingData* td = reinterpret_cast<SqrtTilingData*>(gTd);
    td->numElems = kElems;
    td->coreSpan = kElems;   /* 单核窗口 = 全量（numBlocks=1） */
    td->tileSpan = 2048;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((sqrt<float>), 1, gIn, gOut, gWs, gTd);

    memcpy(hostOut.data(), gOut, kBytes);
    {
        ofstream ofs("float32_output_sqrt_0.bin", ios::binary);
        ofs.write(reinterpret_cast<const char*>(hostOut.data()), kBytes);
    }

    AscendC::GmFree(gIn);
    AscendC::GmFree(gOut);
    AscendC::GmFree(gWs);
    AscendC::GmFree(gTd);
}
