/*!
 * \file test_abs.cpp
 * \brief Abs kernel UT（wisdom_qq 独立实现）
 *
 * CPU 仿真直跑 float 实例（Muls(-1) + Max 复合路径），
 * 输入与 gen_data.py 同源，输出落盘供 compare_data.py 比对。
 */

#include "abs_tiling.h"
#include "../../../op_kernel/abs.cpp"

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class AbsSimSuite : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "[AbsUT] kernel sim start" << endl; }
    static void TearDownTestCase() { cout << "[AbsUT] kernel sim done" << endl; }
};

TEST_F(AbsSimSuite, run_float_path)
{
    constexpr size_t kElems = 16384;
    constexpr size_t kBytes = kElems * sizeof(float);

    /* 正负值交替：(i%9-4)*0.5 覆盖 [-2.0, 2.0]，含 ±0.5 边界 */
    vector<float> hostIn(kElems);
    for (size_t i = 0; i < kElems; i++) {
        hostIn[i] = static_cast<float>(static_cast<int>(i % 9) - 4) * 0.5f;
    }
    vector<float> hostOut(kElems, 0.0f);

    uint8_t* gIn = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gOut = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gWs = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* gTd = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(AbsTilingData)));
    memcpy(gIn, hostIn.data(), kBytes);

    AbsTilingData* td = reinterpret_cast<AbsTilingData*>(gTd);
    td->numElems = kElems;
    td->coreSpan = kElems;
    td->tileSpan = 2048;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((abs<float>), 1, gIn, gOut, gWs, gTd);

    memcpy(hostOut.data(), gOut, kBytes);
    {
        ofstream ofs("float32_output_abs_0.bin", ios::binary);
        ofs.write(reinterpret_cast<const char*>(hostOut.data()), kBytes);
    }

    AscendC::GmFree(gIn);
    AscendC::GmFree(gOut);
    AscendC::GmFree(gWs);
    AscendC::GmFree(gTd);
}
