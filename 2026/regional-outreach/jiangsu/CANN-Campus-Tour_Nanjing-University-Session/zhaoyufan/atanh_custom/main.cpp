#include "acl/acl.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdint.h>
#include <stdio.h>
#include <vector>

// kernel 侧入口（由 KernelAtanhCustom.cpp 编译链接得到）
extern "C" void atanh_custom_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *z,
                                uint8_t *tiling);

#define SUCCESS 0
#define FAILED 1

// 输入张量 shape: [N4, N3, N2, N1]，四维 float16，ND 格式
constexpr uint32_t N4 = 2;
constexpr uint32_t N3 = 2;
constexpr uint32_t N2 = 2;
constexpr uint32_t N1 = 512;
constexpr uint32_t TOTAL_LEN = N4 * N3 * N2 * N1; // 元素总数
constexpr uint32_t BLOCK_DIM = 1;                 // AI Core 数

// float16 容忍误差（硬件 atanh 为近似计算，与 std::atanh 存在精度差异）
constexpr float EPSILON = 1e-2f;

// IEEE 754 half -> float
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FF;
    if (exp == 0) { // 非规格化或零
        return *(float *)&sign;
    }
    if (exp == 0x1F) { // Inf/NaN
        uint32_t bits = sign | 0x7F800000 | (man << 13);
        return *(float *)&bits;
    }
    uint32_t bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    return *(float *)&bits;
}

// float -> IEEE 754 half
static uint16_t fp32_to_fp16(float f) {
    uint32_t bits = *(uint32_t *)&f;
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t man = bits & 0x7FFFFF;
    if (exp <= 0) {
        return (uint16_t)sign; // 下溢 -> 0（简化处理）
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00); // 溢出 -> Inf
    }
    return (uint16_t)(sign | (exp << 10) | (man >> 13));
}

int main() {
    // ACL 初始化
    if (aclInit(nullptr) != SUCCESS) {
        std::cout << "[ERROR] aclInit failed" << std::endl;
        return FAILED;
    }
    aclrtContext context;
    int32_t deviceId = 0;
    if (aclrtSetDevice(deviceId) != SUCCESS || aclrtCreateContext(&context, deviceId) != SUCCESS) {
        std::cout << "[ERROR] set device / create context failed" << std::endl;
        aclFinalize();
        return FAILED;
    }
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 1. 准备主机侧输入输出数据（float16）
    //    atanh 定义域为 (-1, 1)，输入取 (-0.98, 0.98) 区间
    std::vector<uint16_t> xHost(TOTAL_LEN);
    std::vector<uint16_t> zHost(TOTAL_LEN, 0);
    for (uint32_t i = 0; i < TOTAL_LEN; i++) {
        float v = -0.98f + 1.96f * (static_cast<float>(i % 256) / 255.0f);
        xHost[i] = fp32_to_fp16(v);
    }

    // 2. 设备侧内存分配并拷入
    uint8_t *xDevice = nullptr, *zDevice = nullptr, *tilingDevice = nullptr;
    aclrtMalloc((void **)&xDevice, TOTAL_LEN * sizeof(uint16_t), ACL_MEM_MALLOC_HIGHEST_FIRST);
    aclrtMalloc((void **)&zDevice, TOTAL_LEN * sizeof(uint16_t), ACL_MEM_MALLOC_HIGHEST_FIRST);
    // tiling：uint32_t totalLength 一个字段
    uint32_t totalLength = TOTAL_LEN;
    aclrtMalloc((void **)&tilingDevice, sizeof(uint32_t), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(tilingDevice, sizeof(uint32_t), &totalLength, sizeof(uint32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    aclrtMemcpy(xDevice, TOTAL_LEN * sizeof(uint16_t), xHost.data(), TOTAL_LEN * sizeof(uint16_t),
                ACL_MEMCPY_HOST_TO_DEVICE);

    // 3. 启动 kernel
    atanh_custom_do(BLOCK_DIM, nullptr, stream, xDevice, zDevice, tilingDevice);
    aclrtSynchronizeStream(stream);

    // 4. 拷回结果
    aclrtMemcpy(zHost.data(), TOTAL_LEN * sizeof(uint16_t), zDevice, TOTAL_LEN * sizeof(uint16_t),
                ACL_MEMCPY_DEVICE_TO_HOST);

    // 5. 校验结果 z = atanh(x)，使用容差比较
    bool pass = true;
    for (uint32_t i = 0; i < TOTAL_LEN; i++) {
        float x = fp16_to_fp32(xHost[i]);
        float z = fp16_to_fp32(zHost[i]);
        float gold = std::atanh(x);
        if (std::fabs(z - gold) > EPSILON) {
            std::cout << "[ERROR] index " << i << ": " << z << " != atanh(" << x << ") = " << gold << std::endl;
            pass = false;
            break;
        }
    }
    std::cout << (pass ? "[PASSED] atanh_custom test passed!" : "[FAILED] atanh_custom test failed!") << std::endl;

    // 6. 资源释放
    aclrtFree(xDevice);
    aclrtFree(zDevice);
    aclrtFree(tilingDevice);
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return pass ? SUCCESS : FAILED;
}
