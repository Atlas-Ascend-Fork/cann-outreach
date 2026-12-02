// =============================================================================
// add_custom 算子验证程序 (aclnn 单算子 API 调用)
//
// 流程: aclnnInit -> 准备 2D fp16 输入 -> aclnnAddCustomGetWorkspaceSize
//       -> aclnnAddCustom -> 与 Host 侧参考值逐元素比对 -> 释放资源
//
// 编译 (完整参数见 scripts/run_test.py):
//   g++ -std=c++17 -o add_custom_test test_aclnn.cpp \
//       -I<CANN包路径>/include \
//       -I$ASCEND_OPP_PATH/vendors/customize/op_api/include \
//       -L<CANN包路径>/lib64 \
//       -L$ASCEND_OPP_PATH/vendors/customize/op_api/lib \
//       -lcust_opapi -lnnopbase -lacl_rt
//
// 用法: ./add_custom_test [deviceId]
// 全部 shape 用例通过时输出 "test pass"，进程返回 0。
// =============================================================================
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

// 统一的 ACL / aclnn 错误检查
#define CHECK_ACL(expr)                                                    \
    do {                                                                   \
        const int add_custom_test_ret_ = static_cast<int>(expr);           \
        if (add_custom_test_ret_ != ACL_SUCCESS) {                         \
            std::printf("[add_custom_test] %s failed, err=%d, at %s:%d\n", \
                        #expr, add_custom_test_ret_, __FILE__, __LINE__);  \
            return 1;                                                      \
        }                                                                  \
    } while (0)

// 生成一组确定性的 fp16 测试数据 (取值均为小整数，fp16 下加法结果精确可表示)
static void MakeTestData(std::vector<aclFloat16> &x, std::vector<aclFloat16> &y, int64_t count)
{
    x.resize(count);
    y.resize(count);
    for (int64_t i = 0; i < count; ++i) {
        x[i] = aclFloatToFloat16(static_cast<float>((i * 7) % 100));
        y[i] = aclFloatToFloat16(static_cast<float>((i * 13) % 50));
    }
}

// 执行一组 2D shape 验证，返回 0 表示通过
static int RunOneCase(const std::vector<int64_t> &shape, aclrtStream stream)
{
    const int64_t count = shape[0] * shape[1];
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    std::vector<aclFloat16> xHost;
    std::vector<aclFloat16> yHost;
    std::vector<aclFloat16> zHost(static_cast<size_t>(count), aclFloatToFloat16(0.0f));
    MakeTestData(xHost, yHost, count);

    // 1. 申请设备内存并 H2D 拷贝输入
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, bufferSize, xHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDev, bufferSize, yHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 2. 创建张量描述
    // aclCreateTensor 参数: viewDims, viewDimsNum, dataType, stride(nullptr 表示默认连续排布),
    //     offset, format, storageDims, storageDimsNum, tensorData
    aclTensor *xTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                         ACL_FORMAT_ND, shape.data(), shape.size(), xDev);
    aclTensor *yTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                         ACL_FORMAT_ND, shape.data(), shape.size(), yDev);
    aclTensor *zTensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                         ACL_FORMAT_ND, shape.data(), shape.size(), zDev);
    if (xTensor == nullptr || yTensor == nullptr || zTensor == nullptr) {
        std::printf("[add_custom_test] aclCreateTensor failed\n");
        return 1;
    }

    // 3. 获取 workspace 大小并创建算子执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspaceSize, &executor));

    void *workspaceDev = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 4. 执行算子并等待完成
    CHECK_ACL(aclnnAddCustom(workspaceDev, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 5. D2H 拷回结果并与 Host 侧参考值比对
    CHECK_ACL(aclrtMemcpy(zHost.data(), bufferSize, zDev, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    bool pass = true;
    for (int64_t i = 0; i < count; ++i) {
        const float expected = aclFloat16ToFloat(xHost[i]) + aclFloat16ToFloat(yHost[i]);
        const float actual = aclFloat16ToFloat(zHost[i]);
        if (actual != expected) {
            std::printf("[add_custom_test] mismatch at index %lld: expected %f, got %f\n",
                        static_cast<long long>(i), expected, actual);
            pass = false;
            break;
        }
    }

    // 6. 释放资源
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    aclDestroyAclOpExecutor(executor);
    if (workspaceDev != nullptr) {
        aclrtFree(workspaceDev);
    }
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);

    return pass ? 0 : 1;
}

int main(int argc, char **argv)
{
    const int32_t deviceId = (argc > 1) ? static_cast<int32_t>(std::atoi(argv[1])) : 0;

    CHECK_ACL(aclnnInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));

    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 多组 2D shape 用例:
    //   {8, 2048}  : 16384 元素，常规形状
    //   {2, 128}   : 小 shape
    //   {4, 1001}  : 不能被核数/tile 整除，覆盖尾部 (tail) 路径
    //   {3, 777}   : 非 2 的幂 shape，覆盖尾部 (tail) 路径
    //   {16, 4096} : 较大 shape
    const std::vector<std::vector<int64_t>> shapes = {
        {8, 2048},
        {2, 128},
        {4, 1001},
        {3, 777},
        {16, 4096},
    };

    int failedCases = 0;
    for (const auto &shape : shapes) {
        const int rc = RunOneCase(shape, stream);
        std::printf("shape=[%lld, %lld] -> %s\n", static_cast<long long>(shape[0]),
                    static_cast<long long>(shape[1]), rc == 0 ? "pass" : "failed");
        if (rc != 0) {
            ++failedCases;
        }
    }

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    aclnnFinalize();

    if (failedCases == 0) {
        std::printf("test pass\n");
        return 0;
    }
    std::printf("test failed\n");
    return 1;
}
