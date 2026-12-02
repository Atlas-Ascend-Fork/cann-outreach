/**
 * @file verify.cpp
 *
 * AddCustom 算子端到端验证程序（aclnn 单算子 API 调用）。
 *
 * 流程：
 *   1. 初始化 ACL，申请设备内存；
 *   2. 生成 2 维 [N2, N1] float16 输入 x / y 并上传到设备；
 *   3. 调用 aclnnAddCustom 单算子 API 执行算子；
 *   4. 拷贝输出 z 回 Host，与 CPU 参考结果（x + y）逐元素比对；
 *   5. 比对一致输出 "test pass"。
 *
 * 编译与运行方式见 scripts/run_verify.sh。
 *
 * 数据规模约束：Kernel 侧采用固定 (NUM_BLOCKS=8, TILE_NUM=8, BUFFER_NUM=2,
 * STATIC_TILE_LENGTH=128) 流水切分，输入总元素个数必须等于
 * 8 * 8 * 2 * 128 = 16384（如 [8, 2048]、[16, 1024]、[128, 128]、[4, 4096]）。
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#define CHECK_ACL(call) \
    do { \
        aclnnStatus status = (call); \
        if (status != ACL_SUCCESS) { \
            printf("ACL Error: %d at %s:%d\n", status, __FILE__, __LINE__); \
            return -1; \
        } \
    } while (0)

#define CHECK_RTL(call) \
    do { \
        aclError err = (call); \
        if (err != ACL_SUCCESS) { \
            printf("ACL RT Error: %d at %s:%d\n", err, __FILE__, __LINE__); \
            return -1; \
        } \
    } while (0)

// Kernel 侧固定切分参数（与 op_host/add_custom.cpp、op_kernel/add_custom.cpp 保持一致）
constexpr int64_t NUM_BLOCKS = 8;
constexpr int64_t TILE_NUM = 8;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t STATIC_TILE_LENGTH = 128;
constexpr int64_t TOTAL_LENGTH = NUM_BLOCKS * TILE_NUM * BUFFER_NUM * STATIC_TILE_LENGTH;  // 16384

int main(int argc, char **argv)
{
    // 1. 解析输入 shape（默认 [8, 2048]，可传参：./execute_add_op N2 N1）
    int64_t n2 = 8;
    int64_t n1 = 2048;
    if (argc >= 3) {
        n2 = atoll(argv[1]);
        n1 = atoll(argv[2]);
    }
    if (n2 <= 0 || n1 <= 0 || n2 * n1 != TOTAL_LENGTH) {
        printf("输入 shape 非法: N2 x N1 = %lld x %lld，输入总元素个数必须等于 %lld（如 8 2048、128 128）\n",
               static_cast<long long>(n2), static_cast<long long>(n1), static_cast<long long>(TOTAL_LENGTH));
        return -1;
    }
    printf("Verify shape: [%lld, %lld]\n", static_cast<long long>(n2), static_cast<long long>(n1));

    // 2. 初始化 ACL
    CHECK_ACL(aclnnInit(nullptr));

    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));

    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // 3. 准备输入数据。dtype 需与算子原型注册的 DT_FLOAT16 一致；
    //    输入取小整数，fp16 加法结果精确，比对使用严格相等
    const std::vector<int64_t> shape = {n2, n1};
    const int64_t count = n2 * n1;
    size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    std::vector<aclFloat16> input0Host(count);
    std::vector<aclFloat16> input1Host(count);
    std::vector<aclFloat16> outputHost(count, aclFloatToFloat16(0.0f));

    for (int64_t i = 0; i < count; i++) {
        input0Host[i] = aclFloatToFloat16(static_cast<float>(i % 100));
        input1Host[i] = aclFloatToFloat16(static_cast<float>((i * 7 + 13) % 50));
    }

    // 4. 申请设备内存
    void *input0DeviceMem = nullptr;
    void *input1DeviceMem = nullptr;
    void *outputDeviceMem = nullptr;

    CHECK_RTL(aclrtMalloc(&input0DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&input1DeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_RTL(aclrtMalloc(&outputDeviceMem, bufferSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 5. 将输入数据从 Host 拷贝到 Device
    CHECK_RTL(aclrtMemcpy(input0DeviceMem, bufferSize, input0Host.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_RTL(aclrtMemcpy(input1DeviceMem, bufferSize, input1Host.data(), bufferSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 6. 创建 Tensor 描述
    // aclCreateTensor 参数：viewDims, viewDimsNum, dataType, stride(nullptr 表示默认连续排布),
    //     offset, format, storageDims, storageDimsNum, tensorData
    aclTensor *input0 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), input0DeviceMem);
    aclTensor *input1 = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), input1DeviceMem);
    aclTensor *output = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0,
                                        ACL_FORMAT_ND, shape.data(), shape.size(), outputDeviceMem);

    // 7. 计算 workspace 大小并申请内存
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(input0, input1, output, &workspaceSize, &executor));

    void *workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 8. 执行算子
    CHECK_ACL(aclnnAddCustom(workspaceDeviceMem, workspaceSize, executor, stream));

    // 9. 同步等待执行完成
    CHECK_RTL(aclrtSynchronizeStream(stream));

    // 10. 将输出数据从 Device 拷贝回 Host
    CHECK_RTL(aclrtMemcpy(outputHost.data(), bufferSize, outputDeviceMem, bufferSize, ACL_MEMCPY_DEVICE_TO_HOST));

    // 11. 验证结果
    bool pass = true;
    for (int64_t i = 0; i < count; i++) {
        float expected = aclFloat16ToFloat(input0Host[i]) + aclFloat16ToFloat(input1Host[i]);
        float actual = aclFloat16ToFloat(outputHost[i]);
        if (actual != expected) {
            printf("Error at index %lld: expected %f, got %f\n",
                   static_cast<long long>(i), expected, actual);
            pass = false;
            break;
        }
    }

    if (pass) {
        printf("test pass\n");
    } else {
        printf("test failed\n");
    }

    // 12. 释放资源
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
