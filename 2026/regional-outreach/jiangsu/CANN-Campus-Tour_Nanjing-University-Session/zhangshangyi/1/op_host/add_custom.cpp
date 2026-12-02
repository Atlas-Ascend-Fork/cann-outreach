/**
 * @file add_custom.cpp
 * @brief add_custom 算子 Host 侧实现。
 *
 *        职责：
 *          1. 解析二维 Shape [N2, N1] 与可用 AI Core 数；
 *          2. 调用 CalcAddCustomTiling 完成 Tiling 计算；
 *          3. 读取 float16 输入、按 Tiling 分配/补零 GM 缓冲；
 *          4. 通过 add_custom_do (<<<>>> 内核调用符) 下发核函数；
 *          5. 回读并写出有效结果 output/output_z.bin。
 *
 *        数学公式：z = x + y
 *        数据类型：float16，数据格式：ND，Shape：[N2, N1]
 */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "add_custom_tiling.h"
#include "data_utils.h"

#ifndef ASCENDC_CPU_DEBUG
#include "acl/acl.h"
/* 由 op_kernel/add_custom.cpp 编译进 Kernel 动态库，Host 侧只做声明。 */
extern void add_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y,
                          uint8_t *z, AddCustomTilingData tiling);
#else
#include "tikicpulib.h"
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 AddCustomTilingData tiling);
#endif

namespace {
constexpr uint32_t DEFAULT_N2 = 8;
constexpr uint32_t DEFAULT_N1 = 2048;
constexpr uint32_t DEFAULT_CORE_NUM = 8;

const char *INPUT_X_PATH = "./input/input_x.bin";
const char *INPUT_Y_PATH = "./input/input_y.bin";
const char *OUTPUT_Z_PATH = "./output/output_z.bin";

void PrintUsage(const char *prog)
{
    INFO_LOG("Usage: %s [N2] [N1] [coreNum]", prog);
    INFO_LOG("  N2      : shape[0], default %u", DEFAULT_N2);
    INFO_LOG("  N1      : shape[1], default %u", DEFAULT_N1);
    INFO_LOG("  coreNum : available AI Core count, default %u", DEFAULT_CORE_NUM);
    INFO_LOG("  Example : %s 8 2048 8", prog);
}

/** 解析十进制正整数命令行参数 */
bool ParseUint(const char *text, uint32_t &value)
{
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    char *end = nullptr;
    unsigned long parsed = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || parsed == 0 || parsed > 0xFFFFFFFFUL) {
        return false;
    }
    value = static_cast<uint32_t>(parsed);
    return true;
}
}  // namespace

int32_t main(int32_t argc, char *argv[])
{
    uint32_t n2 = DEFAULT_N2;
    uint32_t n1 = DEFAULT_N1;
    uint32_t coreNum = DEFAULT_CORE_NUM;

    if (argc > 1 && (std::strcmp(argv[1], "-h") == 0 ||
                     std::strcmp(argv[1], "--help") == 0)) {
        PrintUsage(argv[0]);
        return 0;
    }
    if (argc > 4) {
        ERROR_LOG("too many arguments");
        PrintUsage(argv[0]);
        return 1;
    }
    if (argc > 1 && !ParseUint(argv[1], n2)) {
        ERROR_LOG("invalid N2: %s", argv[1]);
        return 1;
    }
    if (argc > 2 && !ParseUint(argv[2], n1)) {
        ERROR_LOG("invalid N1: %s", argv[2]);
        return 1;
    }
    if (argc > 3 && !ParseUint(argv[3], coreNum)) {
        ERROR_LOG("invalid coreNum: %s", argv[3]);
        return 1;
    }

    /* 1) Tiling 计算 */
    AddCustomTilingData tiling = CalcAddCustomTiling(n2, n1, coreNum);
    if (tiling.totalLength == 0 || tiling.paddedLength < tiling.totalLength) {
        ERROR_LOG("invalid shape [%u, %u] or coreNum %u", n2, n1, coreNum);
        return 1;
    }
    INFO_LOG("add_custom: shape=[%u, %u], dtype=float16, format=ND", n2, n1);
    INFO_LOG("tiling: totalLength=%u, blockDim=%u, blockLength=%u, tileLength=%u, "
             "tileNum=%u, loopCount=%u, paddedLength=%u",
             tiling.totalLength, tiling.blockDim, tiling.blockLength, tiling.tileLength,
             tiling.tileNum, tiling.tileNum * ADD_CUSTOM_BUFFER_NUM, tiling.paddedLength);

    /* 2) 缓冲区准备：float16 以 uint16_t 原始比特存储，尾部按 Tiling 补零。 */
    const size_t validByteSize = static_cast<size_t>(tiling.totalLength) * sizeof(uint16_t);
    const size_t bufferByteSize = static_cast<size_t>(tiling.paddedLength) * sizeof(uint16_t);

    std::vector<uint8_t> xHost(bufferByteSize, 0);
    std::vector<uint8_t> yHost(bufferByteSize, 0);
    std::vector<uint8_t> zHost(bufferByteSize, 0);

    if (!ReadFile(INPUT_X_PATH, validByteSize, xHost.data(), bufferByteSize) ||
        !ReadFile(INPUT_Y_PATH, validByteSize, yHost.data(), bufferByteSize)) {
        ERROR_LOG("read input data failed, please run scripts/gen_data.py first");
        return 1;
    }

#ifdef ASCENDC_CPU_DEBUG
    /* ---------------- CPU 调测模式（ICPU_RUN_KF） ---------------- */
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(bufferByteSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(bufferByteSize));
    uint8_t *z = static_cast<uint8_t *>(AscendC::GmAlloc(bufferByteSize));
    std::memcpy(x, xHost.data(), bufferByteSize);
    std::memcpy(y, yHost.data(), bufferByteSize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_custom, tiling.blockDim, x, y, z, tiling);

    std::memcpy(zHost.data(), z, bufferByteSize);
    AscendC::GmFree(static_cast<void *>(x));
    AscendC::GmFree(static_cast<void *>(y));
    AscendC::GmFree(static_cast<void *>(z));
#else
    /* ---------------- NPU / 仿真模式（ACL + <<<>>>） ---------------- */
    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *xDevice = nullptr;
    uint8_t *yDevice = nullptr;
    uint8_t *zDevice = nullptr;
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&xDevice), bufferByteSize,
                          ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&yDevice), bufferByteSize,
                          ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&zDevice), bufferByteSize,
                          ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xDevice, bufferByteSize, xHost.data(), bufferByteSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDevice, bufferByteSize, yHost.data(), bufferByteSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    /* 下发核函数：每个 AI Core 处理 blockLength 个元素，内部双缓冲流水执行 z = x + y */
    add_custom_do(tiling.blockDim, stream, xDevice, yDevice, zDevice, tiling);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(zHost.data(), bufferByteSize, zDevice, bufferByteSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));

    CHECK_ACL(aclrtFree(xDevice));
    CHECK_ACL(aclrtFree(yDevice));
    CHECK_ACL(aclrtFree(zDevice));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
#endif

    /* 3) 仅写出有效区间，尾部补零区不参与结果比对。 */
    if (!WriteFile(OUTPUT_Z_PATH, zHost.data(), validByteSize)) {
        ERROR_LOG("write output data failed: %s", OUTPUT_Z_PATH);
        return 1;
    }
    INFO_LOG("output written: %s (%zu bytes)", OUTPUT_Z_PATH, validByteSize);
    return 0;
}
