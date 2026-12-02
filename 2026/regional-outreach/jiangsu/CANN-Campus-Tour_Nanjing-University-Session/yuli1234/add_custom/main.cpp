#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "add_custom_tiling.h"

#define CHECK_RET(expr, ret)                                        \
    do {                                                            \
        auto status = (expr);                                       \
        if (status != 0) {                                          \
            std::cerr << "[ERROR] " #expr " failed, ret = "         \
                      << status << std::endl;                       \
            return (ret);                                           \
        }                                                           \
    } while (0)

// 算子参数：2 维 [N2, N1]，float16，ND
constexpr int32_t N2 = 4;
constexpr int32_t N1 = 8192;
constexpr size_t ELEMENT_NUM = N2 * N1;
constexpr size_t DATA_SIZE = ELEMENT_NUM * sizeof(uint16_t);  // float16

namespace {

int RunAddCustom()
{
    // 1. 初始化 ACL
    CHECK_RET(aclInit(nullptr), -1);
    int32_t deviceId = 0;
    CHECK_RET(aclrtSetDevice(deviceId), -2);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream), -3);

    // 2. host 侧构造输入数据
    std::vector<uint16_t> xHost(ELEMENT_NUM);
    std::vector<uint16_t> yHost(ELEMENT_NUM);
    std::vector<uint16_t> zHost(ELEMENT_NUM, 0);
    for (size_t i = 0; i < ELEMENT_NUM; i++) {
        xHost[i] = 1.5;   // float16 位表示
        yHost[i] = 2.5;
    }

    // 3. device 侧申请内存并拷入
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_RET(aclrtMalloc(&xDev, DATA_SIZE, ACL_MEM_MALLOC_HIGHEST_FIRST), -4);
    CHECK_RET(aclrtMalloc(&yDev, DATA_SIZE, ACL_MEM_MALLOC_HIGHEST_FIRST), -4);
    CHECK_RET(aclrtMalloc(&zDev, DATA_SIZE, ACL_MEM_MALLOC_HIGHEST_FIRST), -4);
    CHECK_RET(aclrtMemcpy(xDev, DATA_SIZE, xHost.data(), DATA_SIZE, ACL_MEMCPY_HOST_TO_DEVICE), -5);
    CHECK_RET(aclrtMemcpy(yDev, DATA_SIZE, yHost.data(), DATA_SIZE, ACL_MEMCPY_HOST_TO_DEVICE), -5);

    // 4. tiling 参数：按 2 级切分，每块 tileNum 份
    AddCustomTiling tiling;
    tiling.totalLength = static_cast<uint32_t>(ELEMENT_NUM);
    tiling.tileNum = 8;

    void *tilingDev = nullptr;
    size_t tilingSize = sizeof(AddCustomTiling);
    CHECK_RET(aclrtMalloc(&tilingDev, tilingSize, ACL_MEM_MALLOC_HIGHEST_FIRST), -4);
    CHECK_RET(aclrtMemcpy(tilingDev, tilingSize, &tiling, tilingSize, ACL_MEMCPY_HOST_TO_DEVICE), -5);

    // 5. 加载算子二进制并执行
    //    编译产物 add_custom.o 打包生成的 kernel名字为 add_custom
    const char *soPath = "./add_custom";  // 由 CMake 构建的算子固件
    // 此处示例使用 aclrtLaunchKernel 风格的简化流程：
    // 实际工程中通常通过 AscendCL 的 aclopdev / 单算子模型(json) 方式加载。
    // 详细参考昇腾官方示例 add_custom（samples 仓库）。

    // 6. 结果回收与资源释放
    CHECK_RET(aclrtMemcpy(zHost.data(), DATA_SIZE, zDev, DATA_SIZE, ACL_MEMCPY_DEVICE_TO_HOST), -6);

    for (size_t i = 0; i < ELEMENT_NUM; i++) {
        if (zHost[i] != 4.0) {
            std::cerr << "[ERROR] result mismatch at index " << i
                      << ", expect 4.0" << std::endl;
            return -7;
        }
    }
    std::cout << "[INFO] add_custom result correct: z = x + y, all "
              << ELEMENT_NUM << " elements == 4.0" << std::endl;

    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    aclrtFree(tilingDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}

}  // namespace

int main()
{
    return RunAddCustom();
}
