/**
 * add_custom 算子 Host 侧调用示例（基于 ACL + CCE Host 编译器）
 *
 * 流程：初始化 ACL -> 分配并填充输入 -> 构造 tiling -> 启动算子 -> 校验结果 -> 释放资源
 *
 * 说明：本文件需使用 CCE 宿主编译器（ccec_host / 昇腾工具链）编译，
 *      它支持通过 <<<blockNum, l2ctrl, stream>>> 语法直接调用设备侧算子。
 */

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "acl/acl.h"

#define SUCCESS 0
#define FAILED 1

using float16 = uint16_t; // IEEE half，仅作载体，计算在设备侧进行

// 设备侧使用 GM_ADDR 宏表示全局内存地址；Host 侧等价定义
#ifndef GM_ADDR
#define GM_ADDR void *
#endif

// 设备侧算子入口（op_kernel/add_custom.cpp 中定义）
extern "C" __global__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling);

// 与 Kernel 侧保持一致：tiling 结构只包含 totalLength 一个 uint32
struct AddCustomTilingData {
    uint32_t totalLength;
};

// IEEE half -> float
inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000U) << 16;
    uint32_t exp = (h & 0x7C00U) >> 10;
    uint32_t man = h & 0x03FFU;
    uint32_t bits;
    if (exp == 0) {
        bits = sign | (man << 13); // 非规格化数按精度要求忽略（测试数据范围内不会出现）
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000U | (man << 13); // Inf/NaN
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// float -> IEEE half（就近舍入）
inline uint16_t FloatToHalf(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t man = bits & 0x007FFFFFU;
    if (((bits >> 23) & 0xFFU) == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7C00U | (man ? 0x0200U : 0)); // Inf/NaN
    }
    if (exp >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00U); // 溢出为 Inf
    }
    if (exp <= 0) {
        return static_cast<uint16_t>(sign); // 下溢为 0
    }
    uint32_t halfMan = man >> 13;
    if (man & 0x1FFFU) {
        halfMan++; // 就近舍入
    }
    if (halfMan & 0x0400U) {
        halfMan >>= 10;
        exp++;
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (halfMan & 0x03FFU));
}

// 校验函数：比较 NPU 计算结果与 CPU 期望结果
bool CheckResult(const std::vector<float16> &zHost, const std::vector<float16> &zExpect)
{
    for (size_t i = 0; i < zHost.size(); i++) {
        float a = HalfToFloat(zHost[i]);
        float b = HalfToFloat(zExpect[i]);
        float diff = a > b ? a - b : b - a;
        if (diff > 1e-3f) {
            std::cout << "Error: idx " << i << " got " << a << ", expect " << b << std::endl;
            return false;
        }
    }
    return true;
}

int main()
{
    // 形状 [N2, N1]，总元素个数 = N2 * N1
    constexpr uint32_t N2 = 4;
    constexpr uint32_t N1 = 1024;
    constexpr uint32_t BLOCK_NUM = 8; // 使用的 AI Core 个数
    const uint32_t totalLength = N2 * N1;
    const uint32_t byteLen = totalLength * sizeof(float16);

    // 1. 初始化 ACL 资源
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // 2. 生成输入数据并计算 CPU 期望结果（half 以 float 中转）
    std::vector<float16> xHost(totalLength), yHost(totalLength), zHost(totalLength), zExpect(totalLength);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (uint32_t i = 0; i < totalLength; i++) {
        float xv = dist(rng), yv = dist(rng);
        xHost[i] = FloatToHalf(xv);
        yHost[i] = FloatToHalf(yv);
        zExpect[i] = FloatToHalf(xv + yv);
    }

    // 3. 分配 Device 内存：输入、输出、tiling
    void *xDev = nullptr, *yDev = nullptr, *zDev = nullptr, *tilingDev = nullptr;
    aclrtMalloc(&xDev, byteLen, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&yDev, byteLen, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&zDev, byteLen, ACL_MEM_MALLOC_NORMAL_ONLY);
    AddCustomTilingData tilingData{totalLength};
    aclrtMalloc(&tilingDev, sizeof(AddCustomTilingData), ACL_MEM_MALLOC_NORMAL_ONLY);

    // 4. 拷贝输入到 Device
    aclrtMemcpy(xDev, byteLen, xHost.data(), byteLen, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDev, byteLen, yHost.data(), byteLen, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(tilingDev, sizeof(tilingData), &tilingData, sizeof(tilingData), ACL_MEMCPY_HOST_TO_DEVICE);

    // 5. 启动算子：CCE Host 编译器支持的内核调用语法
    add_custom<<<BLOCK_NUM, nullptr, stream>>>(xDev, yDev, zDev, tilingDev);

    // 6. 同步并拷回结果
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(zHost.data(), byteLen, zDev, byteLen, ACL_MEMCPY_DEVICE_TO_HOST);

    // 7. 校验
    bool ok = CheckResult(zHost, zExpect);
    std::cout << (ok ? "[PASSED] add_custom result check passed." : "[FAILED] result mismatch.") << std::endl;

    // 8. 释放资源
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    aclrtFree(tilingDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ok ? SUCCESS : FAILED;
}
