/**
 * @file  main.cpp
 * @brief add_custom 算子 Host 侧驱动（Kernel 直调 / KernelLaunch）。
 *
 * 职责：
 *   1. 解析输入 Shape [N2, N1]，按 float16 计算元素总数；
 *   2. 计算 tiling（调用 op_host/add_custom_tiling.cpp）；
 *   3. 按运行模式申请内存、搬入数据、调用核函数、搬出结果；
 *   4. 在 Host 侧用 float32 计算 Golden 并比对精度，输出最大绝对误差。
 *
 * 运行模式由编译期宏 ASCENDC_CPU_DEBUG 区分：
 *   - 定义时：CPU 仿真（ICPU_RUN_KF），内存为 Host 堆内存；
 *   - 未定义：NPU 真机（ACLRT_LAUNCH_KERNEL），内存为 Device 侧 aclrtMalloc。
 *
 * 校验内容（两层，互相独立）：
 *   1. 覆盖性：输出预填 NaN 哨兵，核函数执行后统计残留 NaN，检测"漏写"类 tiling 错误；
 *   2. 精度：有效区间与 float32 金标准逐元素比对（atol / rtol）。
 *
 * 性能统计：--iters=N 时重复下发核函数 N 次，用 Event 统计 Device 侧纯执行时间与有效带宽。
 *
 * 用法：
 *   ./add_custom_main [--n2=32] [--n1=1024] [--block-dim=8] [--iters=1] [--dump-dir=./output]
 */

#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acl/acl.h"

#include "add_custom_tiling.h"

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "aclrtlaunch_add_custom.h"
#endif

namespace {

constexpr int32_t ACL_OK = 0;
constexpr float DEFAULT_ATOL = 1e-3f;
constexpr float DEFAULT_RTOL = 1e-3f;

/** @brief 输出缓冲区预填的 NaN 哨兵：每字节 0xFF，对应 half 位模式 0xFFFF（NaN）。 */
constexpr uint8_t NAN_SENTINEL_BYTE = 0xFF;

/** @brief 命令行参数。 */
struct Options {
    uint32_t n2 = 32;                 // 第 0 维
    uint32_t n1 = 1024;               // 第 1 维
    uint32_t blockDimHint = 8;        // 期望启用的 AI Core 数
    uint32_t iters = 1;               // 性能统计时的核函数重复下发次数
    std::string dumpDir;              // 非空时把输入/输出/金标准落盘为 .bin
    bool dump = false;
};

void PrintUsage(const char* prog)
{
    std::printf("Usage: %s [--n2=32] [--n1=1024] [--block-dim=8] [--iters=1] [--dump-dir=<dir>]\n", prog);
}

bool ParseArgs(int32_t argc, char** argv, Options* opt)
{
    for (int32_t i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            std::exit(0);
        } else if (arg.rfind("--n2=", 0) == 0) {
            opt->n2 = static_cast<uint32_t>(std::strtoul(arg.substr(5).c_str(), nullptr, 10));
        } else if (arg.rfind("--n1=", 0) == 0) {
            opt->n1 = static_cast<uint32_t>(std::strtoul(arg.substr(5).c_str(), nullptr, 10));
        } else if (arg.rfind("--block-dim=", 0) == 0) {
            opt->blockDimHint = static_cast<uint32_t>(std::strtoul(arg.substr(12).c_str(), nullptr, 10));
        } else if (arg.rfind("--iters=", 0) == 0) {
            opt->iters = static_cast<uint32_t>(std::strtoul(arg.substr(8).c_str(), nullptr, 10));
        } else if (arg.rfind("--dump-dir=", 0) == 0) {
            opt->dumpDir = arg.substr(11);
            opt->dump = !opt->dumpDir.empty();
        } else {
            std::fprintf(stderr, "[ERROR] unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    if (opt->n2 == 0 || opt->n1 == 0) {
        std::fprintf(stderr, "[ERROR] n2 / n1 must be positive\n");
        return false;
    }
    if (opt->iters == 0) {
        opt->iters = 1;
    }
    return true;
}

/**
 * @brief 生成输入数据：使用可被 half 精确表示的数值，便于精度比对。
 *        x[i] = (i % 17) * 0.5 ~ [0, 8]
 *        y[i] = (i % 13) * 0.25 ~ [0, 3]
 */
void GenerateInputs(std::vector<float>* x, std::vector<float>* y, uint32_t alignedLength)
{
    x->resize(alignedLength, 0.0f);
    y->resize(alignedLength, 0.0f);
    for (uint32_t i = 0; i < alignedLength; ++i) {
        (*x)[i] = static_cast<float>(i % 17) * 0.5f;
        (*y)[i] = static_cast<float>(i % 13) * 0.25f;
    }
}

/** @brief float32 -> float16（就近舍入），返回 half 的 16 位位模式。 */
uint16_t FloatToHalfBits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    uint32_t mantissa = bits & 0x7FFFFFU;

    if (exponent > 15) {                       // 超出 half 表示范围，饱和到 inf
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent < -24) {                      // 下溢到 0
        return static_cast<uint16_t>(sign);
    }
    if (exponent < -14) {                      // subnormal
        const uint32_t shift = static_cast<uint32_t>(-exponent - 14);
        mantissa = (mantissa | 0x800000U) >> (shift + 13);
        return static_cast<uint16_t>(sign | mantissa);
    }
    // 常规数：取高 10 位尾数并做 round-half-up（对整型测试数据足够）
    // 注意用加法而非按位或：尾数进位需要自然进到指数位（例如 15.9997 -> 16.0）。
    const uint32_t halfExp = static_cast<uint32_t>(exponent + 15) << 10;
    const uint32_t halfMan = (mantissa + (1U << 12)) >> 13;
    return static_cast<uint16_t>(sign | (halfExp + halfMan));
}

/** @brief half 位模式 -> float32（含 subnormal / inf / nan 的完整展开）。 */
float HalfBitsToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    int32_t exponent = static_cast<int32_t>((h >> 10) & 0x1FU);
    uint32_t mantissa = h & 0x3FFU;

    // 带符号零
    if (exponent == 0 && mantissa == 0) {
        const uint32_t bits = sign;
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
    // inf / nan
    if (exponent == 0x1F) {
        const uint32_t bits = sign | 0x7F800000U | (mantissa << 13);
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
    // subnormal：左移到隐藏位出现，再按常规数展开
    if (exponent == 0) {
        while ((mantissa & 0x400U) == 0) {
            mantissa <<= 1;
            --exponent;
        }
        ++exponent;
        mantissa &= 0x3FFU;
    }

    const int32_t fExponent = exponent - 15 + 127;
    const uint32_t fBits = sign | (static_cast<uint32_t>(fExponent) << 23) | (mantissa << 13);
    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(out));
    return out;
}

/** @brief 把 float 数组编码为 half 二进制串。 */
std::vector<uint16_t> EncodeHalf(const std::vector<float>& src, uint32_t length)
{
    std::vector<uint16_t> dst(length, 0);
    for (uint32_t i = 0; i < length; ++i) {
        dst[i] = FloatToHalfBits(src[i]);
    }
    return dst;
}

/** @brief 把 half 二进制串解码为 float 数组。 */
std::vector<float> DecodeHalf(const std::vector<uint16_t>& src, uint32_t length)
{
    std::vector<float> dst(length, 0.0f);
    for (uint32_t i = 0; i < length; ++i) {
        dst[i] = HalfBitsToFloat(src[i]);
    }
    return dst;
}

bool DumpBin(const std::string& dir, const std::string& name, const std::vector<uint16_t>& data)
{
    const std::string path = dir + "/" + name;
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) {
        std::fprintf(stderr, "[WARN] cannot write %s (请确认 dump 目录已存在)\n", path.c_str());
        return false;
    }
    const size_t written = std::fwrite(data.data(), sizeof(uint16_t), data.size(), fp);
    std::fclose(fp);
    std::printf("[INFO] dumped %s (%zu bytes)\n", path.c_str(), written * sizeof(uint16_t));
    return true;
}

/**
 * @brief 精度比对。
 * @return 0 表示通过；非 0 表示超差。
 */
int32_t Verify(const std::vector<float>& z, const std::vector<float>& x, const std::vector<float>& y,
               uint32_t length)
{
    float maxAbsErr = 0.0f;
    uint32_t failCount = 0;
    uint32_t firstFail = 0;

    for (uint32_t i = 0; i < length; ++i) {
        const float golden = x[i] + y[i];
        const float err = std::fabs(z[i] - golden);
        const float tol = DEFAULT_ATOL + DEFAULT_RTOL * std::fabs(golden);
        if (err > maxAbsErr) {
            maxAbsErr = err;
        }
        if (err > tol) {
            if (failCount == 0) {
                firstFail = i;
            }
            ++failCount;
        }
    }

    std::printf("[INFO] max abs error = %.6f, mismatched elements = %u / %u\n", maxAbsErr, failCount, length);
    if (failCount != 0) {
        std::printf("[ERROR] first mismatch at index %u: golden=%.6f\n", firstFail, x[firstFail] + y[firstFail]);
        return 1;
    }
    std::printf("[SUCCESS] add_custom result verification passed\n");
    return 0;
}

/**
 * @brief 输出覆盖性检查：统计对齐区间内仍为 NaN 哨兵的元素个数。
 *
 * 输出缓冲区在核函数执行前被整体预填为 0xFFFF（NaN）。Kernel 的职责是完整覆盖
 * [0, totalLength) 这一对齐区间，因此只要存在残留 NaN，就说明 Kernel 漏写了某些元素
 * （例如 tiling 切分错误、越界核误判等），该问题与数值精度无关，需单独检测。
 *
 * @return 残留 NaN 的元素个数；同时把首个残留位置写入 firstUncovered（可为 nullptr）
 */
uint32_t CheckCoverage(const std::vector<float>& z, uint32_t alignedLength, uint32_t* firstUncovered)
{
    uint32_t uncovered = 0;
    for (uint32_t i = 0; i < alignedLength; ++i) {
        if (z[i] != z[i]) {  // NaN 判定：x != x
            if (uncovered == 0 && firstUncovered != nullptr) {
                *firstUncovered = i;
            }
            ++uncovered;
        }
    }
    return uncovered;
}

}  // namespace

int32_t main(int32_t argc, char** argv)
{
    Options opt;
    if (!ParseArgs(argc, argv, &opt)) {
        PrintUsage(argv[0]);
        return -1;
    }

    const uint32_t rawLength = opt.n2 * opt.n1;
    const uint32_t alignedLength = AlignUpElem(rawLength);

    AddCustomTilingData tiling;
    const uint32_t blockDim = ComputeAddCustomTiling(rawLength, opt.blockDimHint, &tiling);
    if (blockDim == 0) {
        std::fprintf(stderr, "[ERROR] tiling failed, check input shape\n");
        return -1;
    }
    std::printf("[INFO] shape=[%u, %u], totalLength=%u (aligned %u), blockDim=%u, tileLength=%u\n", opt.n2, opt.n1,
                rawLength, tiling.totalLength, blockDim, tiling.tileLength);

    std::vector<float> xHost;
    std::vector<float> yHost;
    GenerateInputs(&xHost, &yHost, alignedLength);

    const std::vector<uint16_t> xHalf = EncodeHalf(xHost, alignedLength);
    const std::vector<uint16_t> yHalf = EncodeHalf(yHost, alignedLength);
    std::vector<uint16_t> zHalf(alignedLength, 0);

    int32_t ret = 0;
    const size_t bufferSize = static_cast<size_t>(alignedLength) * sizeof(uint16_t);
    double elapsedMs = 0.0;

#ifdef ASCENDC_CPU_DEBUG
    // ---------------- CPU 仿真：GM 用 Host 堆内存 ----------------
    void* xDevice = std::malloc(bufferSize);
    void* yDevice = std::malloc(bufferSize);
    void* zDevice = std::malloc(bufferSize);
    if (xDevice == nullptr || yDevice == nullptr || zDevice == nullptr) {
        std::fprintf(stderr, "[ERROR] host memory allocation failed\n");
        std::free(xDevice);
        std::free(yDevice);
        std::free(zDevice);
        return -1;
    }
    std::memcpy(xDevice, xHalf.data(), bufferSize);
    std::memcpy(yDevice, yHalf.data(), bufferSize);
    std::memset(zDevice, NAN_SENTINEL_BYTE, bufferSize);

    // 核函数是幂等的（z = x + y），可重复下发做性能统计
    const auto tBegin = std::chrono::steady_clock::now();
    for (uint32_t it = 0; it < opt.iters; ++it) {
        ICPU_RUN_KF(add_custom, blockDim, static_cast<uint8_t*>(xDevice), static_cast<uint8_t*>(yDevice),
                    static_cast<uint8_t*>(zDevice), tiling);
    }
    const auto tEnd = std::chrono::steady_clock::now();
    elapsedMs = std::chrono::duration<double, std::milli>(tEnd - tBegin).count() / opt.iters;

    std::memcpy(zHalf.data(), zDevice, bufferSize);
    std::free(xDevice);
    std::free(yDevice);
    std::free(zDevice);
#else
    // ---------------- NPU 真机：ACL 资源管理 ----------------
    if (aclInit(nullptr) != ACL_OK) {
        std::fprintf(stderr, "[ERROR] aclInit failed\n");
        return -1;
    }
    if (aclrtSetDevice(0) != ACL_OK) {
        std::fprintf(stderr, "[ERROR] aclrtSetDevice failed\n");
        aclFinalize();
        return -1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_OK) {
        std::fprintf(stderr, "[ERROR] aclrtCreateStream failed\n");
        aclrtResetDevice(0);
        aclFinalize();
        return -1;
    }

    void* xDevice = nullptr;
    void* yDevice = nullptr;
    void* zDevice = nullptr;
    // 页锁定（pinned）Host 内存：避免可分页内存拷贝时的内部中转，H2D / D2H 走 DMA 直达
    void* xPinned = nullptr;
    void* yPinned = nullptr;
    void* zPinned = nullptr;
    aclrtEvent startEvent = nullptr;
    aclrtEvent stopEvent = nullptr;

    // 统一的资源释放路径：正常结束与所有错误分支都走这里，避免泄漏
    auto releaseAcl = [&]() {
        if (startEvent != nullptr) {
            aclrtDestroyEvent(startEvent);
        }
        if (stopEvent != nullptr) {
            aclrtDestroyEvent(stopEvent);
        }
        if (xDevice != nullptr) {
            aclrtFree(xDevice);
        }
        if (yDevice != nullptr) {
            aclrtFree(yDevice);
        }
        if (zDevice != nullptr) {
            aclrtFree(zDevice);
        }
        if (xPinned != nullptr) {
            aclrtFree(xPinned);
        }
        if (yPinned != nullptr) {
            aclrtFree(yPinned);
        }
        if (zPinned != nullptr) {
            aclrtFree(zPinned);
        }
        aclrtDestroyStream(stream);
        aclrtResetDevice(0);
        aclFinalize();
    };

    int32_t aclRet = aclrtMalloc(&xDevice, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclRet |= aclrtMalloc(&yDevice, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclRet |= aclrtMalloc(&zDevice, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclRet |= aclrtMallocHost(&xPinned, bufferSize);
    aclRet |= aclrtMallocHost(&yPinned, bufferSize);
    aclRet |= aclrtMallocHost(&zPinned, bufferSize);
    if (aclRet != ACL_OK) {
        std::fprintf(stderr, "[ERROR] aclrtMalloc / aclrtMallocHost failed\n");
        releaseAcl();
        return -1;
    }

    std::memcpy(xPinned, xHalf.data(), bufferSize);
    std::memcpy(yPinned, yHalf.data(), bufferSize);
    aclrtMemcpy(xDevice, bufferSize, xPinned, bufferSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(yDevice, bufferSize, yPinned, bufferSize, ACL_MEMCPY_HOST_TO_DEVICE);

    // 输出预填 NaN 哨兵：Kernel 若漏写任一对齐区间内的元素，校验阶段可立即定位。
    // 注意这里不是"清零"：哨兵值使输出完整性本身成为一项可检测的断言。
    aclrtMemset(zDevice, bufferSize, static_cast<int32_t>(NAN_SENTINEL_BYTE), bufferSize);

    // 用 Event 统计核函数在 Device 侧的纯执行时间（不含 H2D / D2H）
    aclrtCreateEvent(&startEvent);
    aclrtCreateEvent(&stopEvent);
    aclrtRecordEvent(startEvent, stream);
    for (uint32_t it = 0; it < opt.iters; ++it) {
        ACLRT_LAUNCH_KERNEL(add_custom)(blockDim, stream, xDevice, yDevice, zDevice, tiling);
    }
    aclrtRecordEvent(stopEvent, stream);
    if (aclrtSynchronizeEvent(stopEvent) != ACL_OK) {
        std::fprintf(stderr, "[ERROR] kernel execution failed\n");
        releaseAcl();
        return -1;
    }
    float totalMs = 0.0f;
    aclrtElapsedTime(&totalMs, startEvent, stopEvent);
    elapsedMs = static_cast<double>(totalMs) / opt.iters;

    aclrtMemcpy(zPinned, bufferSize, zDevice, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST);
    std::memcpy(zHalf.data(), zPinned, bufferSize);
    releaseAcl();
#endif

    // ---------------- 性能统计 ----------------
    // 有效带宽按"读 x + 读 y + 写 z"三份流量计算
    {
        const double gigaBytes = 3.0 * static_cast<double>(rawLength) * sizeof(uint16_t) / 1e9;
#ifdef ASCENDC_CPU_DEBUG
        const char* modeLabel = "cpu-sim";
#else
        const char* modeLabel = "npu";
#endif
        if (elapsedMs > 0.0) {
            std::printf("[PERF] mode=%s, iters=%u, avg kernel time = %.4f ms, effective bandwidth = %.3f GB/s\n",
                        modeLabel, opt.iters, elapsedMs, gigaBytes / (elapsedMs * 1e-3));
        } else {
            std::printf("[PERF] mode=%s, iters=%u, avg kernel time = %.4f ms (too small to measure)\n", modeLabel,
                        opt.iters, elapsedMs);
        }
    }

    // ---------------- 结果校验 ----------------
    // 1) 覆盖性：对齐区间内不应残留 NaN 哨兵
    // 2) 精度：有效区间 [0, rawLength) 与 float32 金标准逐元素比对
    const std::vector<float> zHost = DecodeHalf(zHalf, alignedLength);
    uint32_t firstUncovered = 0;
    const uint32_t uncovered = CheckCoverage(zHost, alignedLength, &firstUncovered);
    if (uncovered != 0) {
        std::fprintf(stderr, "[ERROR] %u elements were not written by kernel, first at index %u\n", uncovered,
                     firstUncovered);
        ret = 1;
    } else {
        std::printf("[INFO] coverage check passed: %u / %u elements written\n", alignedLength, alignedLength);
    }
    ret |= Verify(zHost, xHost, yHost, rawLength);

    if (opt.dump) {
        DumpBin(opt.dumpDir, "input_x.bin", xHalf);
        DumpBin(opt.dumpDir, "input_y.bin", yHalf);
        DumpBin(opt.dumpDir, "output_z.bin", zHalf);
        std::vector<float> golden(alignedLength, 0.0f);
        for (uint32_t i = 0; i < alignedLength; ++i) {
            golden[i] = xHost[i] + yHost[i];
        }
        DumpBin(opt.dumpDir, "golden_z.bin", EncodeHalf(golden, alignedLength));
    }

    return ret;
}
