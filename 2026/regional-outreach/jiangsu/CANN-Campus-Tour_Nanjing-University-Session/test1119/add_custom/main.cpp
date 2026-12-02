/**
 * add_custom 算子主程序：z = x + y（shape [N2, N1]，float16，ND）
 *
 * 同一份 main.cpp 供两种构建使用：
 *   - 定义 ASCENDC_CPU_DEBUG：在 x86 上以 CPU 调试方式运行 kernel（ICPU_RUN_KF）；
 *   - 未定义：走 ACL 设备通路，调用 add_custom_do 启动 NPU kernel。
 *
 * 数据约定（默认路径，可用命令行参数覆盖形状）：
 *   输入：./input/x.bin、./input/y.bin      （FP16 原始二进制，行优先）
 *   输出：./output/z.bin
 *
 * 用法：
 *   ./add_custom_cpu  [N2] [N1] [blockDim]
 *   ./add_custom_npu  [N2] [N1] [blockDim]
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "add_custom_tiling.h"

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                 __gm__ AddCustomTilingData *tiling);
#else
#include "acl/acl.h"

extern "C" uint32_t add_custom_do(uint32_t coreNum, void *stream, uint32_t N2, uint32_t N1,
                                  void *x, void *y, void *z);
#endif

namespace {

constexpr uint32_t DEFAULT_N2 = 32;
constexpr uint32_t DEFAULT_N1 = 1024;
constexpr uint32_t DEFAULT_BLOCK_DIM = 8;

bool ReadFile(const char *path, void *buf, size_t bytes)
{
    FILE *fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        std::printf("[add_custom] 无法打开输入文件: %s\n", path);
        return false;
    }
    size_t readBytes = std::fread(buf, 1, bytes, fp);
    std::fclose(fp);
    if (readBytes != bytes) {
        std::printf("[add_custom] 输入文件长度不符: %s（期望 %zu 字节，实际 %zu 字节）\n",
                    path, bytes, readBytes);
        return false;
    }
    return true;
}

bool WriteFile(const char *path, const void *buf, size_t bytes)
{
    FILE *fp = std::fopen(path, "wb");
    if (fp == nullptr) {
        std::printf("[add_custom] 无法写入输出文件: %s\n", path);
        return false;
    }
    size_t written = std::fwrite(buf, 1, bytes, fp);
    std::fclose(fp);
    if (written != bytes) {
        std::printf("[add_custom] 输出写入不完整: %s\n", path);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char *argv[])
{
    const uint32_t n2 = (argc > 1) ? static_cast<uint32_t>(std::atoi(argv[1])) : DEFAULT_N2;
    const uint32_t n1 = (argc > 2) ? static_cast<uint32_t>(std::atoi(argv[2])) : DEFAULT_N1;
    const uint32_t blockDim =
        (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : DEFAULT_BLOCK_DIM;
    if (n2 == 0 || n1 == 0 || blockDim == 0) {
        std::printf("[add_custom] 参数非法：N2/N1/blockDim 必须为正整数\n");
        return -1;
    }

    const size_t elemCount = static_cast<size_t>(n2) * n1;
    const size_t byteSize = elemCount * sizeof(uint16_t);
    if (elemCount < ALIGN_NUM) {
        std::printf("[add_custom] 元素个数 %zu 小于对齐粒度 %u，请按 16 元素补齐后再运行\n",
                    elemCount, ALIGN_NUM);
        return -1;
    }

    AddCustomTilingData tiling;
    AddCustomComputeTiling(static_cast<uint32_t>(elemCount), blockDim, tiling);

    std::printf("[add_custom] N2=%u N1=%u blockDim=%u tileNum=%u tileLength=%u remain=%u\n",
                n2, n1, tiling.blockDim, tiling.tileNum, tiling.tileLength, tiling.remain);

#ifdef ASCENDC_CPU_DEBUG
    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    uint8_t *z = static_cast<uint8_t *>(AscendC::GmAlloc(byteSize));
    if (x == nullptr || y == nullptr || z == nullptr) {
        std::printf("[add_custom] GmAlloc 失败\n");
        return -1;
    }

    if (!ReadFile("./input/x.bin", x, byteSize) || !ReadFile("./input/y.bin", y, byteSize)) {
        return -1;
    }

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(add_custom, tiling.blockDim, x, y, z, &tiling); // CPU 调试入口

    if (!WriteFile("./output/z.bin", z, byteSize)) {
        return -1;
    }

    AscendC::GmFree(static_cast<void *>(x));
    AscendC::GmFree(static_cast<void *>(y));
    AscendC::GmFree(static_cast<void *>(z));
#else
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::printf("[add_custom] aclInit 失败\n");
        return -1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::printf("[add_custom] aclrtSetDevice 失败\n");
        aclFinalize();
        return -1;
    }

    aclrtStream stream = nullptr;
    void *xHost = nullptr;
    void *yHost = nullptr;
    void *zHost = nullptr;
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;

    const size_t hostBytes = byteSize;
    bool ok = true;
    ok = ok && (aclrtMallocHost(&xHost, hostBytes) == ACL_SUCCESS);
    ok = ok && (aclrtMallocHost(&yHost, hostBytes) == ACL_SUCCESS);
    ok = ok && (aclrtMallocHost(&zHost, hostBytes) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&xDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&yDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtMalloc(&zDev, byteSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    ok = ok && (aclrtCreateStream(&stream) == ACL_SUCCESS);
    if (!ok) {
        std::printf("[add_custom] ACL 资源申请失败\n");
        return -1;
    }

    if (!ReadFile("./input/x.bin", xHost, byteSize) || !ReadFile("./input/y.bin", yHost, byteSize)) {
        return -1;
    }
    ok = ok && (aclrtMemcpy(xDev, byteSize, xHost, hostBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    ok = ok && (aclrtMemcpy(yDev, byteSize, yHost, hostBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    if (!ok) {
        std::printf("[add_custom] H2D 拷贝失败\n");
        return -1;
    }

    if (add_custom_do(tiling.blockDim, stream, n2, n1, xDev, yDev, zDev) != 0) {
        std::printf("[add_custom] 算子调用失败\n");
        return -1;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        std::printf("[add_custom] 流同步失败\n");
        return -1;
    }
    if (aclrtMemcpy(zHost, hostBytes, zDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        std::printf("[add_custom] D2H 拷贝失败\n");
        return -1;
    }
    if (!WriteFile("./output/z.bin", zHost, byteSize)) {
        return -1;
    }

    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    aclrtFreeHost(xHost);
    aclrtFreeHost(yHost);
    aclrtFreeHost(zHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif // ASCENDC_CPU_DEBUG

    std::printf("[add_custom] 完成，结果写入 ./output/z.bin\n");
    return 0;
}
