/**
 * @file main.cpp
 * @brief InplaceRsqrt 算子 Host 侧执行入口（基于 AscendCL Kernel Launch）
 *
 * 流程：读取输入 bin -> 计算 tiling -> 拷贝输入/tiling 到 Device ->
 * 启动 Kernel 原位计算 -> 拷回结果 -> 写出输出 bin。
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "acl/acl.h"
#include "inplace_rsqrt_tiling.h"

// tiling 计算函数声明（定义在 op_host/inplace_rsqrt.cpp）
extern "C" InplaceRsqrtTilingData GenerateTiling(int64_t totalLength, uint32_t coreNum);

// Kernel 侧入口声明（定义在 op_kernel/inplace_rsqrt.cpp，随 .o 一起链接）
extern "C" __global__ __aicore__ void inplace_rsqrt(GM_ADDR self, GM_ADDR tiling, GM_ADDR workspace);

namespace {
constexpr int32_t DEVICE_ID = 0;
constexpr uint32_t DEFAULT_CORE_NUM = 8U;

bool ReadFileToVector(const char* path, std::vector<char>& data)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return false;
    }
    std::streamsize size = file.tellg();
    if (size <= 0) {
        return false;
    }
    data.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    file.read(data.data(), size);
    return file.good();
}

bool WriteVectorToFile(const char* path, const void* data, size_t size)
{
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return file.good();
}
} // namespace

int main(int argc, char* argv[])
{
    const char* inputPath = (argc > 1) ? argv[1] : "input/input_x.bin";
    const char* outputPath = (argc > 2) ? argv[2] : "output/output_z.bin";
    uint32_t coreNum = (argc > 3) ? static_cast<uint32_t>(atoi(argv[3])) : DEFAULT_CORE_NUM;

    // 1. ACL 初始化
    if (aclInit(nullptr) != ACL_SUCCESS) {
        fprintf(stderr, "[host] aclInit failed\n");
        return 1;
    }
    aclrtContext context = nullptr;
    if (aclrtSetDevice(DEVICE_ID) != ACL_SUCCESS ||
        aclrtCreateContext(&context, DEVICE_ID) != ACL_SUCCESS) {
        fprintf(stderr, "[host] set device / create context failed\n");
        (void)aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        fprintf(stderr, "[host] create stream failed\n");
        (void)aclrtDestroyContext(context);
        (void)aclFinalize();
        return 1;
    }

    int ret = 1;
    void* selfDevice = nullptr;
    void* tilingDevice = nullptr;
    void* workspaceDevice = nullptr;

    do {
        // 2. 读取输入数据（float16 原始字节，形状 [N4,N3,N2,N1] 已在生成脚本中展平）
        std::vector<char> hostData;
        if (!ReadFileToVector(inputPath, hostData)) {
            fprintf(stderr, "[host] read input file failed: %s\n", inputPath);
            break;
        }
        size_t totalBytes = hostData.size();
        int64_t totalLength = static_cast<int64_t>(totalBytes / sizeof(uint16_t));

        // 3. 计算 tiling 并拷贝到 Device
        InplaceRsqrtTilingData tilingData = GenerateTiling(totalLength, coreNum);
        if (aclrtMalloc(&tilingDevice, sizeof(InplaceRsqrtTilingData), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
            break;
        }
        if (aclrtMemcpy(tilingDevice, sizeof(InplaceRsqrtTilingData), &tilingData,
                        sizeof(InplaceRsqrtTilingData), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            break;
        }

        // 4. 输入拷贝到 Device
        if (aclrtMalloc(&selfDevice, totalBytes, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
            aclrtMemcpy(selfDevice, totalBytes, hostData.data(), totalBytes,
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            break;
        }
        if (aclrtMalloc(&workspaceDevice, 32U, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
            break;
        }

        // 5. 启动 Kernel（原位：输入输出指向同一块 self 内存）
        uint32_t blockDim = (tilingData.blockLength == 0U)
                               ? 1U
                               : ((static_cast<uint32_t>(totalLength) + tilingData.blockLength - 1U) /
                                  tilingData.blockLength);
        ACLRT_LAUNCH_KERNEL(inplace_rsqrt)
        (
            blockDim, stream,
            static_cast<uint8_t*>(selfDevice), static_cast<uint8_t*>(tilingDevice),
            static_cast<uint8_t*>(workspaceDevice));

        if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
            break;
        }

        // 6. 结果拷回并写出（原位结果即 self 内存中的新值）
        std::vector<char> hostResult(totalBytes);
        if (aclrtMemcpy(hostResult.data(), totalBytes, selfDevice, totalBytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            break;
        }
        if (!WriteVectorToFile(outputPath, hostResult.data(), totalBytes)) {
            fprintf(stderr, "[host] write output file failed: %s\n", outputPath);
            break;
        }
        printf("[host] InplaceRsqrt done, elements=%lld, output=%s\n",
               static_cast<long long>(totalLength), outputPath);
        ret = 0;
    } while (false);

    // 7. 资源释放
    if (selfDevice != nullptr) {
        (void)aclrtFree(selfDevice);
    }
    if (tilingDevice != nullptr) {
        (void)aclrtFree(tilingDevice);
    }
    if (workspaceDevice != nullptr) {
        (void)aclrtFree(workspaceDevice);
    }
    (void)aclrtDestroyStream(stream);
    (void)aclrtDestroyContext(context);
    (void)aclrtResetDevice(DEVICE_ID);
    (void)aclFinalize();
    return ret;
}
