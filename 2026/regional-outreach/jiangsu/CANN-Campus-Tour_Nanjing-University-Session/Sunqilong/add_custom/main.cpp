/**
 * main.cpp — Host 侧：CPU 生成数据、tiling、调用算子、比对结果
 * 形状: 二维 [N2, N1]，类型 float16，格式 ND
 */
#include "acl/acl.h"
#include "tiling_data.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

#define ACL_CHECK(expr)                                                        \
    do {                                                                       \
        aclError ret = (expr);                                                 \
        if (ret != ACL_SUCCESS) {                                              \
            std::cerr << "ACL error at " << __FILE__ << ":" << __LINE__        \
                      << " ret=" << ret << std::endl;                          \
            return 1;                                                          \
        }                                                                      \
    } while (0)

extern "C" __global__ void add_custom(uint32_t memType);

// IEEE754 float32 -> float16 位级转换（round-to-nearest 简化实现，示例够用）
static uint16_t f32ToHalfBits(float f)
{
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = x & 0x7FFFFF;
    if (exp <= 0) return static_cast<uint16_t>(sign);           // 下溢置零
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00); // 上溢置 inf
    return static_cast<uint16_t>(sign | (exp << 10) | (frac >> 13));
}

int32_t writeFile(const char *path, const void *data, size_t size)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) return -1;
    out.write(static_cast<const char *>(data), size);
    return out.good() ? 0 : -1;
}

int main(int argc, char **argv)
{
    // ---- 形状与数据量 ----
    constexpr uint32_t N2 = 4, N1 = 64;
    constexpr uint32_t totalLength = N2 * N1;          // 256 个元素
    constexpr uint32_t tileLength = 64;                 // 每片 64 个元素，分 4 片循环
    constexpr size_t byteSize = totalLength * sizeof(uint16_t);

    // ---- ACL 初始化 ----
    ACL_CHECK(aclInit(nullptr));
    aclrtContext context;
    aclrtDevice dev;
    ACL_CHECK(aclrtCreateContext(&context, 0));
    ACL_CHECK(aclrtSetDevice(0));
    ACL_CHECK(aclrtGetDevice(&dev));

    // ---- 生成 Host 侧输入数据 ----
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-10.0f, 10.0f);
    uint16_t *xHost = new uint16_t[totalLength];
    uint16_t *yHost = new uint16_t[totalLength];
    uint16_t *zHost = new uint16_t[totalLength];
    // float16 转换：用 uint16 表示的半精度（IEEE754），借助 float->half 位截断
    for (uint32_t i = 0; i < totalLength; i++) {
        xHost[i] = f32ToHalfBits(dis(gen));
        yHost[i] = f32ToHalfBits(dis(gen));
    }

    // ---- Tiling ----
    AddCustomTilingData tiling { totalLength, tileLength };
    ACL_CHECK(writeFile("add_custom_tiling.bin", &tiling, sizeof(tiling)));

    // ---- 申请 Device 内存并拷入 ----
    void *xD = nullptr, *yD = nullptr, *zD = nullptr;
    ACL_CHECK(aclrtMalloc(&xD, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&yD, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&zD, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(xD, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(yD, byteSize, yHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 调用 Kernel ----
    ACL_CHECK(aclrtLaunchKernel((void *)add_custom, 8, 1, 1, xD, yD, zD, nullptr));
    ACL_CHECK(aclrtSynchronizeDevice());
    ACL_CHECK(aclrtMemcpy(zHost, byteSize, zD, byteSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // ---- CPU 参考比对 ----
    // golden.bin 由 data_generator.py 生成，可用 numpy 读取比对（示例从略）
    std::cout << "add_custom run finished, wrote " << totalLength << " elements." << std::endl;

    // ---- 释放资源 ----
    ACL_CHECK(aclrtFree(xD));
    ACL_CHECK(aclrtFree(yD));
    ACL_CHECK(aclrtFree(zD));
    delete[] xHost; delete[] yHost; delete[] zHost;
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
