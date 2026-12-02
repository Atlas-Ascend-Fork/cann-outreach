/**
 * @file test_add_custom.cpp
 * @brief AddCustom 算子验证程序：通过 aclnn 单算子 API 调用 add_custom 并校验结果
 *
 * 测试场景: x、y 为 [8, 2048]（共 16384 个元素）、float16、ND 格式张量，
 * 校验 z = x + y 逐元素相等。
 * 数据量需满足 totalLength = NUM_BLOCKS(8) * TILE_NUM(8) * BUFFER_NUM(2) *
 * STATIC_TILE_LENGTH(128) = 16384。
 *
 * 编译方式见 scripts/run_test.sh
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    // 1. 初始化 ACL 与设备
    CHECK_ACL(aclnnInit(nullptr));

    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));

    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // 2. 准备输入数据（数据量需与 Kernel/Host 侧 Tiling 参数配套：8*8*2*128 = 16384）
    const std::vector<int64_t> shape = {8, 2048};
    const int64_t count = shape[0] * shape[1];
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    std::vector<aclFloat16> input0Host(count);
    std::vector<aclFloat16> input1Host(count);
    std::vector<aclFloat16> outputHost(count, aclFloatToFloat16(0.0f));

    for (int64_t i = 0; i < count; i++) {
        input0Host[i] = aclFloatToFloat16(static_cast<float>(i % 100));
        input1Host[i] = aclFloatToFloat16(static_cast<float>(i % 100));
    }

    // 3. 申请设备内存
    void *input0DeviceMem = nullptr;
    void *input1DeviceMem = nullptr;
    void *outputDeviceMem = nullptr;
    CHECK_RTL(aclrtMalloc(&input0DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&input1DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&outputDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 4. 输入数据 Host -> Device
    CHECK_RTL(aclrtMemcpy(input0DeviceMem, bufferSize, input0Host.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_RTL(aclrtMemcpy(input1DeviceMem, bufferSize, input1Host.data(), bufferSize,
                          ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. 创建 Tensor 描述（float16、ND 格式、连续排布）
    aclTensor *input0 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), input0DeviceMem);
    aclTensor *input1 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), input1DeviceMem);
    aclTensor *output = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), outputDeviceMem);

    // 6. 计算 workspace 大小并申请设备内存
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(input0, input1, output, &workspaceSize, &executor));

    void *workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 7. 执行算子 z = x + y
    CHECK_ACL(aclnnAddCustom(workspaceDeviceMem, workspaceSize, executor, stream));
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 8. 输出数据 Device -> Host
    CHECK_RTL(aclrtMemcpy(outputHost.data(), bufferSize, outputDeviceMem, bufferSize,
                          ACL_MEMCPY_DEVICE_TO_HOST));

    // 9. 校验结果：z = x + y 逐元素相等
    bool pass = true;
    for (int64_t i = 0; i < count; i++) {
        const float expected = aclFloat16ToFloat(input0Host[i]) + aclFloat16ToFloat(input1Host[i]);
        const float actual = aclFloat16ToFloat(outputHost[i]);
        if (actual != expected) {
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

    // 10. 释放资源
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

    return pass ? 0 : 1;
}
