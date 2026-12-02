/**
 * @file test_add_custom.cpp
 * @brief add_custom 算子验证程序（aclnn 单算子调用）
 *
 * 通过 C/C++ 调用 add_custom 算子包生成的 aclnn 接口，对两个 2-D float16
 * 张量执行 z = x + y，并与 Host 侧参考实现逐元素比较，验证算子正确性。
 *
 * 依赖头文件：
 *   - acl/acl.h              （来自 CANN 工具链）
 *   - aclnn/aclnn_base.h     （来自 CANN 工具链）
 *   - aclnn_add_custom.h     （来自算子包部署后的 op_api/include）
 *
 * 编译与运行方式见 scripts/build_and_test.sh 及 README.md 第五节。
 *
 * 用法：test_add_custom [n2] [n1]   （默认 shape = {4, 256}）
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#define CHECK_ACL(call)                                                        \
  do {                                                                         \
    aclnnStatus status = (call);                                               \
    if (status != ACL_SUCCESS) {                                               \
      printf("[FAIL] ACL error %d at %s:%d\n", static_cast<int>(status),       \
             __FILE__, __LINE__);                                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

#define CHECK_RTL(call)                                                        \
  do {                                                                         \
    aclError err = (call);                                                     \
    if (err != ACL_SUCCESS) {                                                  \
      printf("[FAIL] ACL runtime error %d at %s:%d\n", static_cast<int>(err),  \
             __FILE__, __LINE__);                                              \
      return 1;                                                                \
    }                                                                          \
  } while (0)

int main(int argc, char **argv)
{
    // 形状参数：可选 [n2] [n1]，默认 {4, 256}。
    int64_t n2 = 4, n1 = 256;
    if (argc > 1) n2 = std::atoll(argv[1]);
    if (argc > 2) n1 = std::atoll(argv[2]);
    if (n2 <= 0 || n1 <= 0) {
        printf("[FAIL] invalid shape\n");
        return 1;
    }

    const int64_t count = n2 * n1;
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);
    const std::vector<int64_t> shape = {n2, n1};

    // 1. 初始化 ACL 运行环境
    CHECK_ACL(aclnnInit(nullptr));
    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // 2. 准备 Host 侧输入数据（float16）
    std::vector<aclFloat16> xHost(count), yHost(count), zHost(count, aclFloatToFloat16(0.0f));
    for (int64_t i = 0; i < count; ++i) {
        xHost[i] = aclFloatToFloat16(static_cast<float>(i % 97));
        yHost[i] = aclFloatToFloat16(static_cast<float>((i * 3) % 89));
    }

    // 3. 申请 Device 内存
    void *xDev = nullptr, *yDev = nullptr, *zDev = nullptr;
    CHECK_RTL(aclrtMalloc(&xDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&yDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&zDev, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 4. Host -> Device
    CHECK_RTL(aclrtMemcpy(xDev, bufferSize, xHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_RTL(aclrtMemcpy(yDev, bufferSize, yHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. 创建 aclTensor（float16 / ND）
    aclTensor *xT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                    static_cast<uint32_t>(shape.size()), xDev);
    aclTensor *yT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                    static_cast<uint32_t>(shape.size()), yDev);
    aclTensor *zT = aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), ACL_FLOAT16,
                                    nullptr, 0, ACL_FORMAT_ND, shape.data(),
                                    static_cast<uint32_t>(shape.size()), zDev);
    if (xT == nullptr || yT == nullptr || zT == nullptr) {
        printf("[FAIL] create aclTensor failed\n");
        return 1;
    }

    // 6. 计算 workspace 大小并申请内存
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xT, yT, zT, &workspaceSize, &executor));
    void *workspaceDev = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 7. 执行算子并同步
    CHECK_ACL(aclnnAddCustom(workspaceDev, workspaceSize, executor, stream));
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 8. Device -> Host
    CHECK_RTL(aclrtMemcpy(zHost.data(), bufferSize, zDev, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 9. 与参考实现 x + y 逐元素比较（float16 累加，使用小容差）
    float maxDiff = 0.0f;
    bool pass = true;
    for (int64_t i = 0; i < count; ++i) {
        const float expected = aclFloat16ToFloat(xHost[i]) + aclFloat16ToFloat(yHost[i]);
        const float actual = aclFloat16ToFloat(zHost[i]);
        const float diff = (expected > actual) ? (expected - actual) : (actual - expected);
        if (diff > maxDiff) maxDiff = diff;
        if (diff > 1e-2f) pass = false;
    }
    if (pass) {
        printf("[PASS] add_custom test passed (shape=%ldx%ld, maxDiff=%f)\n",
               static_cast<long>(n2), static_cast<long>(n1), static_cast<double>(maxDiff));
    } else {
        printf("[FAIL] add_custom test FAILED (shape=%ldx%ld, maxDiff=%f)\n",
               static_cast<long>(n2), static_cast<long>(n1), static_cast<double>(maxDiff));
    }

    // 10. 释放资源
    aclDestroyTensor(xT);
    aclDestroyTensor(yT);
    aclDestroyTensor(zT);
    aclDestroyAclOpExecutor(executor);
    if (workspaceDev != nullptr) aclrtFree(workspaceDev);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    CHECK_RTL(aclrtDestroyStream(stream));
    CHECK_RTL(aclrtResetDevice(deviceId));
    aclnnFinalize();

    return pass ? 0 : 1;
}
