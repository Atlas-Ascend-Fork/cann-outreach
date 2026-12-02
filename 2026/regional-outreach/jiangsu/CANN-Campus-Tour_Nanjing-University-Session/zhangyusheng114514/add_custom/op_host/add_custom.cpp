/**
 * @file add_custom.cpp
 * @brief add_custom 的 Host 侧实现（Kernel Launch 直调）。
 *
 * 负责：
 *   1. 校验输入 shape（2 维、非空）并计算 Tiling；
 *   2. 读取 scripts/gen_data.py 生成的 float16 ND 二进制数据；
 *   3. 通过 ACL 分配 Device 内存、下发 add_custom Kernel；
 *   4. 将结果写回 data/output_z.bin，供 scripts/verify_result.py 校验。
 *
 * 用法：./build/add_custom [N2] [N1] [blockDim]
 *   默认 N2=8、N1=2048、blockDim=8。
 */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_add_custom.h"

#include "add_custom_tiling.h"

namespace {

constexpr uint32_t kAlignElements = 16U;      // 32 Byte / sizeof(float16)
constexpr uint32_t kMinElementsPerCore = 256U;
constexpr uint32_t kMaxBlocks = 64U;
constexpr uint32_t kMaxTileElements = 4096U;  // 8 KB per UB buffer
constexpr uint32_t kDefaultN2 = 8U;
constexpr uint32_t kDefaultN1 = 2048U;
constexpr uint32_t kDefaultBlockDim = 8U;

#define CHECK_ACL(expr)                                                        \
    do {                                                                       \
        const aclError aclRet = (expr);                                        \
        if (aclRet != ACL_SUCCESS) {                                           \
            std::fprintf(stderr, "[ERROR] %s failed, aclError=%d\n", #expr,  \
                         static_cast<int>(aclRet));                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1U) / align * align;
}

bool ParseU32(const char* text, uint32_t* value)
{
    if (text == nullptr || value == nullptr || *text == '\0') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0ULL ||
        parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    *value = static_cast<uint32_t>(parsed);
    return true;
}

bool BuildTiling(uint32_t n2, uint32_t n1, uint32_t requestedBlocks,
                 AddCustomTilingData* tiling, std::string* error)
{
    if (n2 == 0U || n1 == 0U) {
        *error = "shape dimensions must be greater than zero";
        return false;
    }
    if (requestedBlocks == 0U) {
        *error = "blockDim must be greater than zero";
        return false;
    }

    const uint64_t total64 = static_cast<uint64_t>(n2) * static_cast<uint64_t>(n1);
    if (total64 > std::numeric_limits<uint32_t>::max()) {
        *error = "N2 * N1 exceeds the uint32_t range supported by this tiling";
        return false;
    }
    const uint32_t totalLength = static_cast<uint32_t>(total64);

    // 数据量很小时少开核，避免大量核空转；最大核数可通过命令行覆盖。
    uint32_t usefulBlocks =
        static_cast<uint32_t>((total64 + kMinElementsPerCore - 1U) / kMinElementsPerCore);
    usefulBlocks = std::max(1U, usefulBlocks);
    uint32_t blockNum = std::min(requestedBlocks, usefulBlocks);
    blockNum = std::min(blockNum, kMaxBlocks);
    blockNum = std::max(1U, blockNum);

    const uint64_t perCore64 = (total64 + blockNum - 1U) / blockNum;
    const uint64_t blockLength64 = ((perCore64 + kAlignElements - 1U) / kAlignElements) * kAlignElements;
    if (blockLength64 > std::numeric_limits<uint32_t>::max()) {
        *error = "aligned block length exceeds the uint32_t range";
        return false;
    }
    const uint32_t blockLength = static_cast<uint32_t>(blockLength64);

    // 每个核约 4 个 tile；同时限制 tile 大小，保证 UB 双缓冲占用可控。
    uint32_t tileLength = AlignUp(static_cast<uint32_t>((blockLength + 3U) / 4U), kAlignElements);
    if (tileLength < 256U) {
        tileLength = std::min(blockLength, 256U);
    }
    tileLength = std::min(tileLength, kMaxTileElements);
    tileLength = std::min(tileLength, blockLength);
    if (tileLength < kAlignElements) {
        tileLength = kAlignElements;
    }

    tiling->totalLength = totalLength;
    tiling->blockLength = blockLength;
    tiling->tileLength = tileLength;
    tiling->blockNum = blockNum;
    tiling->tileNum = (blockLength + tileLength - 1U) / tileLength;
    tiling->reserved = 0U;
    return true;
}

size_t FileSize(const std::string& path)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        return 0U;
    }
    const std::streamsize size = static_cast<std::streamsize>(input.tellg());
    if (size <= 0) {
        return 0U;
    }
    return static_cast<size_t>(size);
}

bool ReadFile(const std::string& path, void* buffer, size_t expectedBytes)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        std::fprintf(stderr, "[ERROR] cannot open %s\n", path.c_str());
        return false;
    }
    input.read(static_cast<char*>(buffer), static_cast<std::streamsize>(expectedBytes));
    if (!input || static_cast<size_t>(input.gcount()) != expectedBytes) {
        std::fprintf(stderr, "[ERROR] failed to read %zu bytes from %s\n",
                     expectedBytes, path.c_str());
        return false;
    }
    return true;
}

bool WriteFile(const std::string& path, const void* buffer, size_t bytes)
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        std::fprintf(stderr, "[ERROR] cannot create %s\n", path.c_str());
        return false;
    }
    output.write(static_cast<const char*>(buffer), static_cast<std::streamsize>(bytes));
    if (!output) {
        std::fprintf(stderr, "[ERROR] failed to write %s\n", path.c_str());
        return false;
    }
    return true;
}

std::string JoinPath(const std::string& directory, const char* name)
{
    if (directory.empty()) {
        return std::string(name);
    }
    const char last = directory.back();
    if (last == '/' || last == '\\') {
        return directory + name;
    }
    return directory + "/" + name;
}

void PrintUsage(const char* program)
{
    std::printf("Usage: %s [N2] [N1] [blockDim]\n", program);
    std::printf("  N2        shape[0], default %u\n", kDefaultN2);
    std::printf("  N1        shape[1], default %u\n", kDefaultN1);
    std::printf("  blockDim  number of AI Cores, default %u\n", kDefaultBlockDim);
}

}  // namespace

int main(int argc, char* argv[])
{
    if (argc > 4) {
        PrintUsage(argv[0]);
        return 1;
    }

    uint32_t n2 = kDefaultN2;
    uint32_t n1 = kDefaultN1;
    uint32_t requestedBlocks = kDefaultBlockDim;
    if ((argc > 1 && !ParseU32(argv[1], &n2)) ||
        (argc > 2 && !ParseU32(argv[2], &n1)) ||
        (argc > 3 && !ParseU32(argv[3], &requestedBlocks))) {
        std::fprintf(stderr, "[ERROR] N2, N1 and blockDim must be positive integers\n");
        PrintUsage(argv[0]);
        return 1;
    }

    AddCustomTilingData tiling{};
    std::string tilingError;
    if (!BuildTiling(n2, n1, requestedBlocks, &tiling, &tilingError)) {
        std::fprintf(stderr, "[ERROR] tiling failed: %s\n", tilingError.c_str());
        return 1;
    }

    const char* dataDirEnv = std::getenv("ADD_CUSTOM_DATA_DIR");
    const std::string dataDir = (dataDirEnv == nullptr || *dataDirEnv == '\0')
        ? std::string("data")
        : std::string(dataDirEnv);
    const std::string inputXPath = JoinPath(dataDir, "input_x.bin");
    const std::string inputYPath = JoinPath(dataDir, "input_y.bin");
    const std::string outputZPath = JoinPath(dataDir, "output_z.bin");

    const size_t totalLength = static_cast<size_t>(tiling.totalLength);
    const size_t tensorBytes = totalLength * sizeof(uint16_t);

    std::printf("[INFO] add_custom: shape=[%u, %u], dtype=float16, format=ND\n", n2, n1);
    std::printf("[INFO] tiling: totalLength=%u, blockNum=%u, blockLength=%u, "
                "tileLength=%u, tileNum=%u\n",
                tiling.totalLength, tiling.blockNum, tiling.blockLength,
                tiling.tileLength, tiling.tileNum);
    std::printf("[INFO] data dir: %s\n", dataDir.c_str());

    if (FileSize(inputXPath) != tensorBytes || FileSize(inputYPath) != tensorBytes) {
        std::fprintf(stderr,
                     "[ERROR] input file size mismatch: expected %zu bytes for shape [%u, %u].\n"
                     "        Run: python3 scripts/gen_data.py --n2 %u --n1 %u\n",
                     tensorBytes, n2, n1, n2, n1);
        return 1;
    }

    std::vector<uint16_t> xHost(totalLength);
    std::vector<uint16_t> yHost(totalLength);
    std::vector<uint16_t> zHost(totalLength);
    if (!ReadFile(inputXPath, xHost.data(), tensorBytes) ||
        !ReadFile(inputYPath, yHost.data(), tensorBytes)) {
        return 1;
    }

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void* xDevice = nullptr;
    void* yDevice = nullptr;
    void* zDevice = nullptr;
    void* tilingDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&xDevice, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDevice, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zDevice, tensorBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&tilingDevice, sizeof(AddCustomTilingData), ACL_MEM_MALLOC_HUGE_FIRST));

    CHECK_ACL(aclrtMemcpy(xDevice, tensorBytes, xHost.data(), tensorBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDevice, tensorBytes, yHost.data(), tensorBytes,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(tilingDevice, sizeof(AddCustomTilingData), &tiling,
                          sizeof(AddCustomTilingData), ACL_MEMCPY_HOST_TO_DEVICE));

    // workspace 当前未使用，传 nullptr；tiling 位于 Device GM。
    ACLRT_LAUNCH_KERNEL(add_custom)(tiling.blockNum, stream, xDevice, yDevice, zDevice,
                                    nullptr, tilingDevice);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    CHECK_ACL(aclrtMemcpy(zHost.data(), tensorBytes, zDevice, tensorBytes,
                          ACL_MEMCPY_DEVICE_TO_HOST));
    if (!WriteFile(outputZPath, zHost.data(), tensorBytes)) {
        return 1;
    }

    CHECK_ACL(aclrtFree(tilingDevice));
    CHECK_ACL(aclrtFree(zDevice));
    CHECK_ACL(aclrtFree(yDevice));
    CHECK_ACL(aclrtFree(xDevice));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(0));
    CHECK_ACL(aclFinalize());

    std::printf("[INFO] wrote %s (%zu bytes)\n", outputZPath.c_str(), tensorBytes);
    std::printf("[INFO] verify with: python3 scripts/verify_result.py\n");
    return 0;
}
