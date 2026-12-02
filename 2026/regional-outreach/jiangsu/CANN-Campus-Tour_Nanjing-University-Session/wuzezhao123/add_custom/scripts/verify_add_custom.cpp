/**
 * @file verify_add_custom.cpp
 *
 * add_custom 算子端到端验证程序（通过单算子 API / aclnn 调用）。
 *
 * 验证流程:
 *   1. 初始化 ACL 与设备
 *   2. 构造 2 维 float16 ND 输入张量 x、y（Shape: [8, 2048]）
 *   3. 通过 aclnnAddCustom 执行算子
 *   4. 将输出 z 拷回 Host，与 x + y 逐元素比对
 *   5. 释放资源，输出 "test pass" / "test failed"
 *
 * 编译方式见 scripts/run_test.sh。
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#define CHECK_ACL(call)                                                        \
    do {                                                                       \
        aclnnStatus status = (call);                                           \
        if (status != ACL_SUCCESS) {                                           \
            printf("ACL Error: %d at %s:%d\n", status, __FILE__, __LINE__);    \
            return -1;                                                         \
        }                                                                      \
    } while (0)

#define CHECK_RTL(call)                                                        \
    do {                                                                       \
        aclError err = (call);                                                 \
        if (err != ACL_SUCCESS) {                                              \
            printf("ACL RT Error: %d at %s:%d\n", err, __FILE__, __LINE__);    \
            return -1;                                                         \
        }                                                                      \
    } while (0)

int main()
{
    // 1. 初始化 ACL
    CHECK_ACL(aclnnInit(nullptr));

    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));

    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // 2. 准备输入数据: 2 维 Shape [8, 2048]，数据类型 float16，数据格式 ND
    const std::vector<int64_t> shape = {8, 2048};
    const int64_t count = shape[0] * shape[1];
    size_t bufferSize = count * sizeof(aclFloat16);

    std::vector<aclFloat16> input0Host(count);
    std::vector<aclFloat16> input1Host(count);
    std::vector<aclFloat16> outputHost(count, aclFloatToFloat16(0.0f));

    for (int64_t i = 0; i < count; i++) {
        input0Host[i] = aclFloatToFloat16(static_cast<float>(i % 100));
        input1Host[i] = aclFloatToFloat16(static_cast<float>((i * 7) % 100));
    }

    // 3. 申请设备内存
    void *input0DeviceMem = nullptr;
    void *input1DeviceMem = nullptr;
    void *outputDeviceMem = nullptr;
    CHECK_RTL(aclrtMalloc(&input0DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&input1DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&outputDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 4. Host -> Device 拷贝输入
    CHECK_RTL(aclrtMemcpy(input0DeviceMem, bufferSize, input0Host.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_RTL(aclrtMemcpy(input1DeviceMem, bufferSize, input1Host.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. 创建 Tensor 描述
    aclTensor *input0 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(),
                                        input0DeviceMem);
    aclTensor *input1 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(),
                                        input1DeviceMem);
    aclTensor *output = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(),
                                        outputDeviceMem);

    // 6. 计算 workspace 大小并申请内存
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(input0, input1, output, &workspaceSize, &executor));

    void *workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 7. 执行算子
    CHECK_ACL(aclnnAddCustom(workspaceDeviceMem, workspaceSize, executor, stream));

    // 8. 同步等待执行完成
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 9. Device -> Host 拷贝输出
    CHECK_RTL(aclrtMemcpy(outputHost.data(), bufferSize, outputDeviceMem, bufferSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));

    // 10. 逐元素验证: z == x + y（float16 精度允许 1e-2 容差）
    bool pass = true;
    for (int64_t i = 0; i < count; i++) {
        float expected = aclFloat16ToFloat(input0Host[i]) + aclFloat16ToFloat(input1Host[i]);
        float actual = aclFloat16ToFloat(outputHost[i]);
        if (std::abs(expected - actual) > 1e-2f) {
            printf("Error at index %lld: expected %f, got %f\n", static_cast<long long>(i),
                   expected, actual);
            pass = false;
            break;
        }
    }

    if (pass) {
        printf("test pass\n");
    } else {
        printf("test failed\n");
    }

    // 11. 释放资源
    aclDestroyTensor(input0);
    aclDestroyTensor(input1);
    aclDestroyTensor(output);
    aclDestroyAclOpExecutor(executor);
    if (workspaceDeviceMem != nullptr) {
        aclrtFree(workspaceDeviceMem);
    }
    aclrtFree(input0DeviceMem);
    aclrtFree(input1DeviceMem);
    aclrtFree(outputDeviceMem);
    CHECK_RTL(aclrtDestroyStream(stream));
    CHECK_RTL(aclrtResetDevice(deviceId));
    aclnnFinalize();

    return pass ? 0 : -1;
}
