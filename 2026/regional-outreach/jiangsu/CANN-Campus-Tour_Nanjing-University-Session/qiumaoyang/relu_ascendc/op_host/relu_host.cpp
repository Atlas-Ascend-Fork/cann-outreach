/**
 * @file relu_host.cpp
 * @brief Relu 算子 Host 侧实现（Kernel 直调方式）。
 *
 * 职责：
 *   1. 解析命令行参数（4 维 shape、核数、输入输出文件路径）；
 *   2. 调用 relu::ComputeReluTiling() 计算 Tiling，并把 Tiling 数据拷贝到 GM tiling buffer；
 *   3. 申请 Host/Device 内存、读写二进制数据文件；
 *   4. 下发 Kernel：CPU 调试模式（tikicpulib）或真机模式（ACL + Kernel Launch）。
 *
 * ReLU: y[i] = max(x[i], 0)，float16，ND，4 维 shape [N4, N3, N2, N1]。
 */
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "data_utils.h"
#include "relu_tiling.h"

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
// CPU 调试模式下直接调用 Kernel 函数（由 op_kernel/relu_kernel.cpp 提供）
extern "C" __global__ __aicore__ void relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
#else
#include "acl/acl.h"
// 真机 / 仿真模式下通过封装函数下发 Kernel（由 op_kernel/relu_kernel.cpp 提供）
extern void relu_custom_do(uint32_t blockDim, void *stream, uint8_t *x, uint8_t *y, uint8_t *tiling);
#endif

namespace {
constexpr uint32_t kDimNum = 4U;
constexpr int32_t kExitSuccess = 0;
constexpr int32_t kExitFailure = 1;

/** @brief Host 侧命令行选项。 */
struct Options {
    uint64_t shape[kDimNum] = {2U, 2U, 4U, 128U};
    uint32_t blockDim = 0U;  // 0 表示由 Tiling 模块选择默认核数
    uint32_t deviceId = 0U;
    std::string inputPath = "./input/input_x.bin";
    std::string outputPath = "./output/output_y.bin";
    bool showHelp = false;
};

void PrintUsage(const char *prog)
{
    printf("Relu 算子直调程序（Ascend C Kernel Launch），y = max(x, 0)，float16 / ND / 4 维\n");
    printf("用法: %s [选项]\n\n", prog);
    printf("选项:\n");
    printf("  --shape <N4,N3,N2,N1>  4 维 shape，逗号/空格分隔，默认 2,2,4,128\n");
    printf("  --block-dim <N>        参与计算的 AI Core 个数，默认 0（由 Tiling 自动选择，"
           "取值范围 [0, %u]，且不能超过设备实际 AIV 核数）\n",
           static_cast<unsigned int>(relu::kMaxBlockNum));
    printf("  --device-id <N>        NPU 设备编号，默认 0（仅真机模式有效）\n");
    printf("  --input <FILE>         输入二进制文件，默认 ./input/input_x.bin\n");
    printf("  --output <FILE>        输出二进制文件，默认 ./output/output_y.bin\n");
    printf("  -h, --help             打印本帮助信息\n\n");
    printf("示例:\n");
    printf("  %s --shape 2,2,4,128 --input input/input_x.bin --output output/output_y.bin\n", prog);
}

bool ParseUint(const std::string &text, uint64_t &value)
{
    if (text.empty()) {
        return false;
    }
    uint64_t result = 0U;
    for (const char ch : text) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (result > (UINT64_MAX - digit) / 10U) {
            return false;
        }
        result = result * 10U + digit;
    }
    value = result;
    return true;
}

/**
 * @brief 解析 4 维 shape 字符串，支持 "2,2,4,128" / "2 2 4 128" / "[2,2,4,128]" / "2x2x4x128"。
 */
bool ParseShape(const std::string &text, uint64_t (&shape)[kDimNum])
{
    std::string normalized;
    normalized.reserve(text.size());
    for (const char ch : text) {
        if (ch == '[' || ch == ']' || ch == 'x' || ch == 'X' || ch == '*') {
            normalized.push_back(',');
        } else if (ch != ' ' && ch != '\t') {
            normalized.push_back(ch);
        }
    }

    std::vector<std::string> dims;
    std::string current;
    for (const char ch : normalized) {
        if (ch == ',') {
            if (!current.empty()) {
                dims.push_back(current);
                current.clear();
            }
        } else {
            current.push_back(ch);
        }
    }
    if (!current.empty()) {
        dims.push_back(current);
    }
    if (dims.size() != kDimNum) {
        return false;
    }

    for (uint32_t i = 0U; i < kDimNum; ++i) {
        if (!ParseUint(dims[i], shape[i])) {
            return false;
        }
    }
    return true;
}

bool ParseOptions(int32_t argc, char **argv, Options &options)
{
    for (int32_t i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto takeValue = [&i, argc, argv](std::string &out) -> bool {
            if (i + 1 >= argc) {
                return false;
            }
            out = argv[++i];
            return true;
        };

        if (arg == "--help" || arg == "-h") {
            options.showHelp = true;
            return true;
        }

        std::string value;
        if (arg == "--shape") {
            if (!takeValue(value) || !ParseShape(value, options.shape)) {
                ERROR_LOG("非法的 --shape 参数: \"%s\"，期望格式为 N4,N3,N2,N1", value.c_str());
                return false;
            }
        } else if (arg == "--block-dim") {
            uint64_t blockDim = 0U;
            if (!takeValue(value) || !ParseUint(value, blockDim) || blockDim > relu::kMaxBlockNum) {
                ERROR_LOG("非法的 --block-dim 参数: \"%s\"，取值范围 [0, %u]", value.c_str(),
                          static_cast<unsigned int>(relu::kMaxBlockNum));
                return false;
            }
            options.blockDim = static_cast<uint32_t>(blockDim);
        } else if (arg == "--device-id") {
            uint64_t deviceId = 0U;
            if (!takeValue(value) || !ParseUint(value, deviceId) || deviceId > INT32_MAX) {
                ERROR_LOG("非法的 --device-id 参数: \"%s\"", value.c_str());
                return false;
            }
            options.deviceId = static_cast<uint32_t>(deviceId);
        } else if (arg == "--input") {
            if (!takeValue(value)) {
                ERROR_LOG("选项 %s 缺少参数值", arg.c_str());
                return false;
            }
            options.inputPath = value;
        } else if (arg == "--output") {
            if (!takeValue(value)) {
                ERROR_LOG("选项 %s 缺少参数值", arg.c_str());
                return false;
            }
            options.outputPath = value;
        } else {
            ERROR_LOG("未知选项: %s", arg.c_str());
            return false;
        }
    }
    return true;
}

void PrintTilingInfo(const relu::ReluTilingData &tiling, const Options &options)
{
    INFO_LOG("shape = [%llu, %llu, %llu, %llu]",
             static_cast<unsigned long long>(options.shape[0]),
             static_cast<unsigned long long>(options.shape[1]),
             static_cast<unsigned long long>(options.shape[2]),
             static_cast<unsigned long long>(options.shape[3]));
    INFO_LOG("tiling: totalLength = %llu, blockNum = %u, numPerCore = %u, tileLength = %u, "
             "tailNumLastCore = %u",
             static_cast<unsigned long long>(tiling.totalLength), tiling.blockNum, tiling.numPerCore,
             tiling.tileLength, tiling.tailNumLastCore);
}

#ifdef ASCENDC_CPU_DEBUG
/**
 * @brief CPU 调试模式（tikicpulib）：直接在 Host 上模拟执行 Kernel。
 */
int32_t RunOnCpu(const Options &options, const relu::ReluTilingData &tiling, uint64_t byteSize)
{
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *tilingBuffer = static_cast<uint8_t *>(AscendC::GmAlloc(sizeof(relu::ReluTilingData)));
    if (x == nullptr || y == nullptr || tilingBuffer == nullptr) {
        ERROR_LOG("GmAlloc failed, byteSize = %llu",
                  static_cast<unsigned long long>(byteSize));
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(tilingBuffer);
        return kExitFailure;
    }
    std::memcpy(tilingBuffer, &tiling, sizeof(relu::ReluTilingData));

    size_t fileSize = 0U;
    if (!ReadFile(options.inputPath, fileSize, x, byteSize)) {
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(tilingBuffer);
        return kExitFailure;
    }
    if (fileSize != byteSize) {
        ERROR_LOG("input file size mismatch: expect %llu bytes, got %zu bytes (shape 与数据文件不匹配?)",
                  static_cast<unsigned long long>(byteSize), fileSize);
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(tilingBuffer);
        return kExitFailure;
    }
    INFO_LOG("input file: %s (%zu bytes)", options.inputPath.c_str(), fileSize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(relu_custom, tiling.blockNum, x, y, tilingBuffer);

    const bool writeOk = WriteFile(options.outputPath, y, byteSize);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(tilingBuffer);
    if (!writeOk) {
        return kExitFailure;
    }
    INFO_LOG("output file: %s (%llu bytes)", options.outputPath.c_str(),
             static_cast<unsigned long long>(byteSize));
    return kExitSuccess;
}
#else
/**
 * @brief 真机 / 仿真模式：通过 ACL 申请设备内存并下发 Kernel。
 */
int32_t RunOnNpu(const Options &options, const relu::ReluTilingData &tiling, uint64_t byteSize)
{
    int32_t status = kExitSuccess;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    uint8_t *xHost = nullptr;
    uint8_t *yHost = nullptr;
    void *xDevice = nullptr;
    void *yDevice = nullptr;
    void *tilingDevice = nullptr;

    auto check = [&status](aclError ret, const char *expr) -> bool {
        if (ret != ACL_SUCCESS) {
            ERROR_LOG("%s failed, aclError = %d", expr, static_cast<int32_t>(ret));
            status = kExitFailure;
            return false;
        }
        return true;
    };

    if (!check(aclInit(nullptr), "aclInit")) {
        goto cleanup;
    }
    if (!check(aclrtSetDevice(static_cast<int32_t>(options.deviceId)), "aclrtSetDevice")) {
        aclFinalize();
        goto cleanup;
    }
    deviceSet = true;
    if (!check(aclrtCreateStream(&stream), "aclrtCreateStream")) {
        goto cleanup;
    }

    if (!check(aclrtMallocHost(reinterpret_cast<void **>(&xHost), byteSize), "aclrtMallocHost(x)")) {
        goto cleanup;
    }
    if (!check(aclrtMallocHost(reinterpret_cast<void **>(&yHost), byteSize), "aclrtMallocHost(y)")) {
        goto cleanup;
    }
    if (!check(aclrtMalloc(&xDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(x)")) {
        goto cleanup;
    }
    if (!check(aclrtMalloc(&yDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(y)")) {
        goto cleanup;
    }
    if (!check(aclrtMalloc(&tilingDevice, sizeof(relu::ReluTilingData), ACL_MEM_MALLOC_HUGE_FIRST),
               "aclrtMalloc(tiling)")) {
        goto cleanup;
    }
    if (!check(aclrtMemcpy(tilingDevice, sizeof(relu::ReluTilingData), &tiling,
                           sizeof(relu::ReluTilingData), ACL_MEMCPY_HOST_TO_DEVICE),
               "aclrtMemcpy(tiling)")) {
        goto cleanup;
    }

    {
        size_t fileSize = 0U;
        if (!ReadFile(options.inputPath, fileSize, xHost, byteSize)) {
            status = kExitFailure;
            goto cleanup;
        }
        if (fileSize != byteSize) {
            ERROR_LOG("input file size mismatch: expect %llu bytes, got %zu bytes (shape 与数据文件不匹配?)",
                      static_cast<unsigned long long>(byteSize), fileSize);
            status = kExitFailure;
            goto cleanup;
        }
        INFO_LOG("input file: %s (%zu bytes)", options.inputPath.c_str(), fileSize);
    }
    if (!check(aclrtMemcpy(xDevice, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE),
               "aclrtMemcpy(x)")) {
        goto cleanup;
    }

    relu_custom_do(tiling.blockNum, stream, static_cast<uint8_t *>(xDevice),
                   static_cast<uint8_t *>(yDevice), static_cast<uint8_t *>(tilingDevice));
    if (!check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream")) {
        goto cleanup;
    }
    if (!check(aclrtMemcpy(yHost, byteSize, yDevice, byteSize, ACL_MEMCPY_DEVICE_TO_HOST),
               "aclrtMemcpy(y)")) {
        goto cleanup;
    }
    if (!WriteFile(options.outputPath, yHost, byteSize)) {
        status = kExitFailure;
        goto cleanup;
    }
    INFO_LOG("output file: %s (%llu bytes)", options.outputPath.c_str(),
             static_cast<unsigned long long>(byteSize));

cleanup:
    if (tilingDevice != nullptr) {
        (void)aclrtFree(tilingDevice);
    }
    if (xDevice != nullptr) {
        (void)aclrtFree(xDevice);
    }
    if (yDevice != nullptr) {
        (void)aclrtFree(yDevice);
    }
    if (xHost != nullptr) {
        (void)aclrtFreeHost(xHost);
    }
    if (yHost != nullptr) {
        (void)aclrtFreeHost(yHost);
    }
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        (void)aclrtResetDevice(static_cast<int32_t>(options.deviceId));
    }
    (void)aclFinalize();
    return status;
}
#endif
}  // namespace

int32_t main(int32_t argc, char **argv)
{
    Options options;
    if (!ParseOptions(argc, argv, options)) {
        PrintUsage(argv[0]);
        return kExitFailure;
    }
    if (options.showHelp) {
        PrintUsage(argv[0]);
        return kExitSuccess;
    }

    relu::ReluTilingData tiling{};
    if (!relu::ComputeReluTiling(options.shape, options.blockDim, tiling)) {
        ERROR_LOG("计算 Tiling 失败，请检查 shape 是否合法");
        return kExitFailure;
    }
    const uint64_t byteSize = tiling.totalLength * static_cast<uint64_t>(relu::kElementSize);
    PrintTilingInfo(tiling, options);

#ifdef ASCENDC_CPU_DEBUG
    INFO_LOG("run mode: CPU debug (tikicpulib)");
    return RunOnCpu(options, tiling, byteSize);
#else
    INFO_LOG("run mode: NPU (device id = %u)", options.deviceId);
    return RunOnNpu(options, tiling, byteSize);
#endif
}
