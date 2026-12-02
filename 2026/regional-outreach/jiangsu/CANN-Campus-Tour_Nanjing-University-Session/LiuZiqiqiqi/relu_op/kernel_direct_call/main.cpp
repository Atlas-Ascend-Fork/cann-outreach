/*!
 * \file    main.cpp
 * \brief   Relu 核函数直接调用验证程序（核函数运行验证）
 *
 * 编译运行环境：安装了 CANN 的 Linux 主机，编译方式见 CMakeLists.txt 与 README。
 *
 * 验证流程：
 *   1. 初始化昇腾设备（InitAscendC）；
 *   2. 创建 4D float16 输入张量 x 与输出张量 y（shape = [2, 4, 32, 64]）；
 *   3. 生成随机输入数据并上传到设备；
 *   4. 构建 ReluTilingData 并上传到 GM；
 *   5. 通过 CallAscendC 启动 relu 核函数；
 *   6. 下载输出 y，与 CPU 参考结果 relu(x) 逐元素比对。
 *
 * 说明：half 域下的 Relu 为精确运算（x > 0 取 x，否则取 0），
 *       CPU 参考结果与 NPU 输出做精确比对。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "tik_tensor.h"
#include "tikcomm.h"
#include "vector_tic.h"

#include "relu_tiling_data.h"

// relu 核函数声明（实现在 op_kernel/relu.cpp）
extern "C" __global__ __aicore__ void relu(__gm__ uint8_t *x, __gm__ uint8_t *y, __gm__ uint8_t *workspace,
                                           __gm__ uint8_t *tiling);

#define DEVICE_ID 0
#define TILE_LEN  2048  ///< 与 Tiling/kernel 保持一致
#define WS_SIZE   64    ///< workspace 字节数（仅占位）

/*!
 * \brief float32 -> float16（舍入到最近偶数；测试数据域内足够精确）
 */
static uint16_t FloatToHalf(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // +inf
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign); // 0 / 次正规数（按 0 处理，对测试精度无影响）
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

/*!
 * \brief float16 -> float32（精确转换）
 */
static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else { // 次正规数
            uint32_t e = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            u = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13); // inf
    } else {
        u = sign | (((exp + 127 - 15) & 0xFFu) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int main()
{
    // 1. 初始化设备
    if (InitAscendC(DEVICE_ID) != 0) {
        std::printf("[FAIL] InitAscendC failed\n");
        return -1;
    }

    // 2. 4D shape [2, 4, 32, 64]，共 16384 个元素
    Shape shape = {2, 4, 32, 64};
    const int64_t totalLength = 2 * 4 * 32 * 64;

    auto x = TikTensor::Create("x", DataFormat::FORMAT_ND, shape, DataType::DT_FLOAT16);
    auto y = TikTensor::Create("y", DataFormat::FORMAT_ND, shape, DataType::DT_FLOAT16);
    if (x == nullptr || y == nullptr) {
        std::printf("[FAIL] create tensor failed\n");
        return -1;
    }

    // 3. 生成随机输入（host 侧以 half 存储，保证与 GM 中数据完全一致）
    std::vector<uint16_t> xHost(totalLength);
    std::vector<float> xRef(totalLength);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (int64_t i = 0; i < totalLength; ++i) {
        float f = dist(rng);
        xHost[i] = FloatToHalf(f);
        xRef[i] = HalfToFloat(xHost[i]);
    }

    // 4. 构建 Tiling 数据与 workspace（各占一小块 GM，按 float16 元素分配）
    ReluTilingData tilingData;
    tilingData.totalLength = static_cast<uint32_t>(totalLength);
    tilingData.tileNum = static_cast<uint32_t>((totalLength + TILE_LEN - 1) / TILE_LEN);

    auto ws = TikTensor::Create("ws", DataFormat::FORMAT_ND,
                                Shape{WS_SIZE / 2, 1, 1, 1}, DataType::DT_FLOAT16);
    auto td = TikTensor::Create("td", DataFormat::FORMAT_ND,
                                Shape{static_cast<int64_t>(sizeof(ReluTilingData)) / 2, 1, 1, 1},
                                DataType::DT_FLOAT16);
    if (ws == nullptr || td == nullptr) {
        std::printf("[FAIL] create tiling tensor failed\n");
        return -1;
    }

    // 5. 上传输入 / Tiling 数据 / workspace
    if (CopyDataToDevice(x->GetData(), xHost.data(), static_cast<uint32_t>(xHost.size() * sizeof(uint16_t))) != 0) {
        std::printf("[FAIL] copy x to device failed\n");
        return -1;
    }
    if (CopyDataToDevice(td->GetData(), &tilingData, sizeof(ReluTilingData)) != 0) {
        std::printf("[FAIL] copy tiling to device failed\n");
        return -1;
    }
    std::vector<uint16_t> wsHost(WS_SIZE / 2, 0);
    if (CopyDataToDevice(ws->GetData(), wsHost.data(), static_cast<uint32_t>(wsHost.size() * sizeof(uint16_t))) != 0) {
        std::printf("[FAIL] copy workspace to device failed\n");
        return -1;
    }

    // 6. 启动核函数
    CallAscendC<relu>(x->GetData(), y->GetData(), ws->GetData(), td->GetData());

    // 7. 下载输出并与 CPU 参考结果比对
    std::vector<uint16_t> yHost(totalLength);
    if (CopyDataToHost(yHost.data(), y->GetData(), static_cast<uint32_t>(yHost.size() * sizeof(uint16_t))) != 0) {
        std::printf("[FAIL] copy y to host failed\n");
        return -1;
    }

    int mismatch = 0;
    for (int64_t i = 0; i < totalLength; ++i) {
        float expect = (xRef[i] > 0.0f) ? xRef[i] : 0.0f;
        float got = HalfToFloat(yHost[i]);
        if (got != expect) {
            ++mismatch;
            if (mismatch <= 5) {
                std::printf("mismatch @%ld: input=%f, expect=%f, got=%f\n", static_cast<long>(i), xRef[i], expect, got);
            }
        }
    }

    DeinitAscendC(DEVICE_ID);

    if (mismatch == 0) {
        std::printf("[PASS] Relu kernel verified, total elements = %ld, all match.\n", static_cast<long>(totalLength));
        return 0;
    }
    std::printf("[FAIL] %d / %ld elements mismatch.\n", mismatch, static_cast<long>(totalLength));
    return 1;
}
