/**
 * InplaceRsqrt 算子 Host 侧实现
 *
 * 流程：ACL 初始化 -> 申请单块 Device 内存 -> 读取输入 bin -> H2D 拷贝
 *       -> 启动 Kernel（原位覆盖）-> 同步 -> D2H 拷贝 -> 写回结果 bin
 *       -> 精度校验 -> 释放资源
 *
 * 用法：./inplace_rsqrt <input.bin> <output.bin> [N4] [N3] [N2] [N1]
 *   默认 Shape [2, 4, 8, 128]，总元素数 8192；numBlocks=8, tileNum=8
 */
#include "acl/acl.h"
#include "kernel_operator.h"
#include "inplace_rsqrt_tiling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

// Kernel 入口声明（实现在 op_kernel/inplace_rsqrt.cpp）
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self,
                                                    uint32_t blockLength,
                                                    uint32_t tileNum,
                                                    uint32_t tileLength);

// Tiling 计算（实现在 inplace_rsqrt_tiling.cpp）
bool ComputeInplaceRsqrtTiling(uint32_t totalLength, uint32_t numBlocks,
                               uint32_t tileNum, InplaceRsqrtTilingData& tiling);

#define CHECK_ACL(expr)                                                      \
    do {                                                                     \
        aclError ret = (expr);                                               \
        if (ret != ACL_SUCCESS) {                                            \
            std::fprintf(stderr, "[ERROR] %s failed, ret=%d\n", #expr, ret); \
            return 1;                                                        \
        }                                                                    \
    } while (0)

// half(bit) -> float，用于 Host 侧精度校验
static float HalfToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 0x1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    float f;
    if (exp == 0) {
        f = std::ldexp((float)mant, -24);
    } else if (exp == 31) {
        f = (mant == 0) ? INFINITY : NAN;
    } else {
        f = std::ldexp(1.0f + (float)mant / 1024.0f, (int)exp - 15);
    }
    return sign ? -f : f;
}

static bool ReadBin(const char* path, std::vector<uint16_t>& data, size_t count) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "[ERROR] cannot open %s\n", path);
        return false;
    }
    data.resize(count);
    in.read(reinterpret_cast<char*>(data.data()), count * sizeof(uint16_t));
    if ((size_t)in.gcount() != count * sizeof(uint16_t)) {
        std::fprintf(stderr, "[ERROR] %s size mismatch\n", path);
        return false;
    }
    return true;
}

static bool WriteBin(const char* path, const std::vector<uint16_t>& data) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "[ERROR] cannot create %s\n", path);
        return false;
    }
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(uint16_t));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <input.bin> <output.bin> [N4] [N3] [N2] [N1]\n", argv[0]);
        return 1;
    }
    const char* inPath = argv[1];
    const char* outPath = argv[2];

    // 4 维 Shape [N4, N3, N2, N1]
    const uint32_t N4 = (argc > 3) ? (uint32_t)std::atoi(argv[3]) : 2;
    const uint32_t N3 = (argc > 4) ? (uint32_t)std::atoi(argv[4]) : 4;
    const uint32_t N2 = (argc > 5) ? (uint32_t)std::atoi(argv[5]) : 8;
    const uint32_t N1 = (argc > 6) ? (uint32_t)std::atoi(argv[6]) : 128;
    const uint32_t totalLength = N4 * N3 * N2 * N1;

    const uint32_t numBlocks = 8;
    const uint32_t tileNum = 8;

    InplaceRsqrtTilingData tiling;
    if (!ComputeInplaceRsqrtTiling(totalLength, numBlocks, tileNum, tiling)) {
        std::fprintf(stderr, "[ERROR] invalid tiling for totalLength=%u, numBlocks=%u, tileNum=%u\n",
                     totalLength, numBlocks, tileNum);
        return 1;
    }
    std::printf("[INFO] shape=[%u,%u,%u,%u] totalLength=%u numBlocks=%u tileNum=%u tileLength=%u\n",
                N4, N3, N2, N1, totalLength, numBlocks, tileNum, tiling.tileLength);

    // 读取输入数据（float16 原始比特），并保留副本用于校验
    std::vector<uint16_t> hSelf, hOrigin;
    if (!ReadBin(inPath, hSelf, totalLength)) {
        return 1;
    }
    hOrigin = hSelf;

    // 1. ACL 初始化
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 申请单块 Device 内存（原位：输入与输出共用）
    const size_t byteSize = (size_t)totalLength * sizeof(uint16_t);
    uint16_t* dSelf = nullptr;
    CHECK_ACL(aclrtMalloc((void**)&dSelf, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 3. Host -> Device
    CHECK_ACL(aclrtMemcpy(dSelf, byteSize, hSelf.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 4. 启动 Kernel（原位覆盖 dSelf）
    inplace_rsqrt<<<numBlocks, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(dSelf), tiling.blockLength, tiling.tileNum, tiling.tileLength);

    // 5. 同步
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 6. Device -> Host（读回被覆盖的同一块内存）
    CHECK_ACL(aclrtMemcpy(hSelf.data(), byteSize, dSelf, byteSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 7. 写回结果
    if (!WriteBin(outPath, hSelf)) {
        return 1;
    }

    // 8. 精度校验：expected = 1 / sqrt(original)
    int errors = 0;
    float maxAbsErr = 0.0f;
    for (uint32_t i = 0; i < totalLength; ++i) {
        float x = HalfToFloat(hOrigin[i]);
        float expected = 1.0f / std::sqrt(x);
        float actual = HalfToFloat(hSelf[i]);
        float err = std::fabs(actual - expected);
        if (err > maxAbsErr) maxAbsErr = err;
        // half 的 rsqrt 结果有约 1~2 ULP 的固有误差，留 2e-3 相对容差
        if (err > 2e-3f * std::fmax(1.0f, std::fabs(expected))) {
            if (errors < 5) {
                std::printf("[WARN] mismatch @%u: got %.6f, expected %.6f\n", i, actual, expected);
            }
            ++errors;
        }
    }
    if (errors == 0) {
        std::printf("[PASS] inplace_rsqrt: %u elements, max abs error %.6f\n", totalLength, maxAbsErr);
    } else {
        std::printf("[FAIL] %d / %u elements mismatch, max abs error %.6f\n", errors, totalLength, maxAbsErr);
    }

    // 9. 释放资源
    aclrtFree(dSelf);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return errors == 0 ? 0 : 1;
}
