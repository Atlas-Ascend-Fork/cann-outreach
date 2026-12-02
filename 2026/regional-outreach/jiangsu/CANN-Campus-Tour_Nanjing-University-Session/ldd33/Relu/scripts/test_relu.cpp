/**
 * @file test_relu.cpp
 * @brief Relu算子aclnn单算子API调用验证程序
 *
 * 验证方式：
 *   1. 构造4维shape {1, 1, 8, 2048}（共16384个元素，可被 8核×8块×2双缓冲=128 整除）、
 *      float16、ND格式的输入张量x，取值范围[-50, 49]（同时覆盖负值与非负值）；
 *   2. 通过aclnnReluGetWorkspaceSize + aclnnRelu在NPU上执行Relu；
 *   3. 将输出拷回Host，与CPU参考值 max(0, x) 逐元素比对；
 *   4. 全部一致输出 "test pass"，否则输出 "test failed"。
 *
 * 编译与运行方式见同目录 verify.sh 或工程根目录 README.md。
 */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_relu.h"  // Relu算子构建时生成的aclnn调用头文件

#define CHECK_ACL(call)                                              \
    do {                                                             \
        aclnnStatus status = (call);                                 \
        if (status != ACL_SUCCESS) {                                 \
            printf("ACL Error: %d at %s:%d\n", status, __FILE__, __LINE__); \
            return -1;                                               \
        }                                                            \
    } while (0)

#define CHECK_RTL(call)                                              \
    do {                                                             \
        aclError err = (call);                                       \
        if (err != ACL_SUCCESS) {                                    \
            printf("ACL RT Error: %d at %s:%d\n", err, __FILE__, __LINE__); \
            return -1;                                               \
        }                                                            \
    } while (0)

// 4维shape [N4, N3, N2, N1]，元素总数 16384（可被128整除），与算子Tiling约束配套
static const std::vector<int64_t> kShape = {1, 1, 8, 2048};

int main()
{
    // 1. 初始化ACL
    CHECK_ACL(aclnnInit(nullptr));

    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));

    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // 2. 准备输入数据：float16，取值范围[-50, 49]，覆盖负值（Relu置0）与非负值（原样输出）
    const int64_t count = kShape[0] * kShape[1] * kShape[2] * kShape[3];
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    std::vector<aclFloat16> inputHost(count);
    std::vector<aclFloat16> outputHost(count, aclFloatToFloat16(0.0f));
    for (int64_t i = 0; i < count; i++) {
        inputHost[i] = aclFloatToFloat16(static_cast<float>((i % 100) - 50));
    }

    // 3. 申请设备内存
    void *inputDeviceMem = nullptr;
    void *outputDeviceMem = nullptr;
    CHECK_RTL(aclrtMalloc(&inputDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&outputDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 4. 将输入数据从Host拷贝到Device
    CHECK_RTL(aclrtMemcpy(inputDeviceMem, bufferSize, inputHost.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 5. 创建Tensor描述（ND格式，连续排布）
    aclTensor *input = aclCreateTensor(kShape.data(), static_cast<int32_t>(kShape.size()), ACL_FLOAT16, nullptr, 0,
                                       ACL_FORMAT_ND, kShape.data(), static_cast<int32_t>(kShape.size()),
                                       inputDeviceMem);
    aclTensor *output = aclCreateTensor(kShape.data(), static_cast<int32_t>(kShape.size()), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, kShape.data(), static_cast<int32_t>(kShape.size()),
                                        outputDeviceMem);

    // 6. 计算workspace大小并申请内存
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnReluGetWorkspaceSize(input, output, &workspaceSize, &executor));

    void *workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 7. 执行算子
    CHECK_ACL(aclnnRelu(workspaceDeviceMem, workspaceSize, executor, stream));

    // 8. 同步等待执行完成
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 9. 将输出数据从Device拷贝回Host
    CHECK_RTL(aclrtMemcpy(outputHost.data(), bufferSize, outputDeviceMem, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 10. 与CPU参考值 max(0, x) 逐元素比对
    bool pass = true;
    for (int64_t i = 0; i < count; i++) {
        const float expected = std::max(0.0f, aclFloat16ToFloat(inputHost[i]));
        const float actual = aclFloat16ToFloat(outputHost[i]);
        if (actual != expected) {
            printf("Error at index %lld: expected %f, got %f\n", static_cast<long long>(i), expected, actual);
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
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyAclOpExecutor(executor);
    if (workspaceDeviceMem != nullptr) {
        aclrtFree(workspaceDeviceMem);
    }
    aclrtFree(inputDeviceMem);
    aclrtFree(outputDeviceMem);
    CHECK_RTL(aclrtDestroyStream(stream));
    CHECK_RTL(aclrtResetDevice(deviceId));
    aclnnFinalize();

    return pass ? 0 : -1;
}
