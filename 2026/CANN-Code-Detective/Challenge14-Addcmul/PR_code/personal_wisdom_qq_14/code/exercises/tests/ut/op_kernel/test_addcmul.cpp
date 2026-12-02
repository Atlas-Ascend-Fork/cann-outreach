/*!
 * \file test_addcmul.cpp
 * \brief Addcmul kernel UT（wisdom_qq 独立实现）
 *
 * CPU 仿真直跑 float 实例（mul → muls → add 分解路径），
 * 三输入与 gen_data.py 同源，输出落盘供 compare_data.py 比对。
 */

#include "addcmul_tiling.h"
#include "../../../op_kernel/addcmul.cpp"

#include <vector>
#include <iostream>
#include <cstdint>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

class AddcmulSimSuite : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "[AddcmulUT] kernel sim start" << endl; }
    static void TearDownTestCase() { cout << "[AddcmulUT] kernel sim done" << endl; }
};

TEST_F(AddcmulSimSuite, run_float_path)
{
    constexpr size_t kElems = 16384;
    constexpr size_t kBytes = kElems * sizeof(float);
    constexpr float kValue = -0.5f;  /* 与 gen_data.py 的 golden 一致 */

    /* 三输入模式与 gen_data.py 同源：
       input = (i%11-5)*0.1 ∈ [-0.5, 0.5]
       x1    = (i%7-3)*0.5  ∈ [-1.5, 1.5]
       x2    = 0.5 + (i%5)*0.25 ∈ [0.5, 1.5] */
    vector<float> hostBase(kElems), hostA(kElems), hostB(kElems), hostOut(kElems, 0.0f);
    for (size_t i = 0; i < kElems; i++) {
        hostBase[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.1f;
        hostA[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f;
        hostB[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }

    uint8_t* gBase = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gA = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gB = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gOut = static_cast<uint8_t*>(AscendC::GmAlloc(kBytes));
    uint8_t* gWs = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    uint8_t* gTd = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(AddcmulTilingData)));
    memcpy(gBase, hostBase.data(), kBytes);
    memcpy(gA, hostA.data(), kBytes);
    memcpy(gB, hostB.data(), kBytes);

    AddcmulTilingData* td = reinterpret_cast<AddcmulTilingData*>(gTd);
    td->numElems = kElems;
    td->coreSpan = kElems;
    td->tileSpan = 2048;
    td->scale = kValue;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((addcmul<float>), 1, gBase, gA, gB, gOut, gWs, gTd);

    vector<float> hostGot(kElems, 0.0f);
    memcpy(hostGot.data(), gOut, kBytes);
    {
        ofstream ofs("float32_output_addcmul_0.bin", ios::binary);
        ofs.write(reinterpret_cast<const char*>(hostGot.data()), kBytes);
    }

    AscendC::GmFree(gBase);
    AscendC::GmFree(gA);
    AscendC::GmFree(gB);
    AscendC::GmFree(gOut);
    AscendC::GmFree(gWs);
    AscendC::GmFree(gTd);
}
