/**
 * @file main.cpp
 * @brief add_custom 算子的 aclnn 单算子调用验证程序（C++ / ACL）
 *
 * 验证流程:
 *   1. 初始化 ACL，设置设备与 stream；
 *   2. 在 host 侧构造 float16 输入 x、y（shape 需与 kernel 侧
 *      NUM_BLOCKS*TILE_NUM*BUFFER_NUM*STATIC_TILE_LENGTH 配套，本例为 16384）；
 *   3. 申请 HBM 设备内存并 H2D 拷贝 x、y；
 *   4. 构造 aclTensor（x、y、z，float16 / ND / 连续内存）；
 *   5. 调用 aclnnAddCustomGetWorkspaceSize + aclnnAddCustom + aclnnExecute；
 *   6. D2H 拷回 z，与 host 参考值 x+y 逐元素比对；
 *   7. 释放资源，输出 "test pass" / "test fail"。
 *
 * 依赖:
 *   - CANN 软件包（acl/aclnn 头文件与库）
 *   - 已安装的自定义算子包（提供 aclnn_add_custom.h 与 libcust_opapi.so）
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#define CHECK_ACL(call)                                                         \
    do {                                                                        \
        aclnnStatus status = (call);                                            \
        if (status != ACL_SUCCESS) {                                            \
            std::printf("ACL Error: %d at %s:%d\n", status, __FILE__, __LINE__); \
            return -1;                                                          \
        }                                                                       \
    } while (0)

#define CHECK_RTL(call)                                                         \
    do {                                                                        \
        aclError err = (call);                                                  \
        if (err != ACL_SUCCESS) {                                               \
            std::printf("ACL RT Error: %d at %s:%d\n", err, __FILE__, __LINE__); \
            return -1;                                                          \
        }                                                                       \
    } while (0)

int main()
{
    // ---- 1. 初始化 ACL ----
    CHECK_ACL(aclnnInit(nullptr));
    const int32_t deviceId = 0;
    CHECK_RTL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_RTL(aclrtCreateStream(&stream));

    // ---- 2. 准备输入数据 ----
    // 本算子 kernel 侧: NUM_BLOCKS=8, TILE_NUM=8, BUFFER_NUM=2, STATIC_TILE_LENGTH=128
    // => totalLength 需满足 totalLength / 8 / 8 / 2 == 128，即 totalLength == 16384。
    // 这里取 shape = {8, 2048}（2 维，符合 [N2, N1]，数据类型 float16 / ND）。
    const std::vector<int64_t> shape = {8, 2048};
    const int64_t count = shape[0] * shape[1];
    const size_t bufferSize = static_cast<size_t>(count) * sizeof(aclFloat16);

    std::vector<aclFloat16> input0Host(count);
    std::vector<aclFloat16> input1Host(count);
    std::vector<aclFloat16> outputHost(count, aclFloatToFloat16(0.0f));
    std::vector<float> refHost(count, 0.0f);

    for (int64_t i = 0; i < count; i++) {
        float v0 = static_cast<float>(i % 100);
        float v1 = static_cast<float>((i * 7) % 100);
        input0Host[i] = aclFloatToFloat16(v0);
        input1Host[i] = aclFloatToFloat16(v1);
        refHost[i] = v0 + v1;  // host 参考值: z = x + y
    }

    // ---- 3. 申请 HBM 设备内存 ----
    void* input0DeviceMem = nullptr;
    void* input1DeviceMem = nullptr;
    void* outputDeviceMem = nullptr;
    CHECK_RTL(aclrtMalloc(&input0DeviceMem, bufferSize, aclMemAllocatorType::ACL_HBM));
    CHECK_RTL(aclrtMalloc(&input1DeviceMem, bufferSize, aclMemAllocatorType::ACL_HBM));
    CHECK_RTL(aclrtMalloc(&outputDeviceMem, bufferSize, aclMemAllocatorType::ACL_HBM));

    // ---- 4. H2D 拷贝输入 ----
    CHECK_RTL(aclrtMemcpy(input0DeviceMem, bufferSize, input0Host.data(), bufferSize,
                          aclMemcpyKind::ACL_MEMCPY_H2D));
    CHECK_RTL(aclrtMemcpy(input1DeviceMem, bufferSize, input1Host.data(), bufferSize,
                          aclMemcpyKind::ACL_MEMCPY_H2D));

    // ---- 5. 构造 aclTensor（float16 / ND / 连续内存）----
    const int32_t dim = static_cast<int32_t>(shape.size());
    std::vector<int64_t> stride(shape.size(), 1);
    for (int32_t d = dim - 2; d >= 0; d--) {
        stride[d] = stride[d + 1] * shape[d + 1];
    }

    aclTensor* xTensor = aclCreateTensor(shape.data(), dim, input0DeviceMem,
                                         aclDataType::ACL_FLOAT16, stride.data(),
                                         aclFormat::ACL_FORMAT_ND,
                                         aclMemType::ACL_MEM_TYPE_DEVICE);
    aclTensor* yTensor = aclCreateTensor(shape.data(), dim, input1DeviceMem,
                                         aclDataType::ACL_FLOAT16, stride.data(),
                                         aclFormat::ACL_FORMAT_ND,
                                         aclMemType::ACL_MEM_TYPE_DEVICE);
    aclTensor* zTensor = aclCreateTensor(shape.data(), dim, outputDeviceMem,
                                         aclDataType::ACL_FLOAT16, stride.data(),
                                         aclFormat::ACL_FORMAT_ND,
                                         aclMemType::ACL_MEM_TYPE_DEVICE);

    // ---- 6. 调用 aclnn 单算子 API ----
    void* workspace = nullptr;
    int64_t workspaceSize = 0;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspace, &workspaceSize));

    void* workspaceDeviceMem = nullptr;
    if (workspaceSize > 0) {
        CHECK_RTL(aclrtMalloc(&workspaceDeviceMem, workspaceSize, aclMemAllocatorType::ACL_HBM));
        workspace = workspaceDeviceMem;
    }

    aclOpExecutor* executor = aclnnAddCustom(workspace, workspaceSize, xTensor, yTensor, zTensor);
    CHECK_ACL(aclnnExecute(executor, stream));

    // ---- 7. D2H 拷回结果并校验 ----
    CHECK_RTL(aclrtMemcpy(outputHost.data(), bufferSize, outputDeviceMem, bufferSize,
                          aclMemcpyKind::ACL_MEMCPY_D2H));

    const float eps = 1e-2f;  // float16 精度容差
    bool pass = true;
    float maxErr = 0.0f;
    for (int64_t i = 0; i < count; i++) {
        float got = aclFloat16ToFloat(outputHost[i]);
        float err = std::fabs(got - refHost[i]);
        if (err > maxErr) {
            maxErr = err;
        }
        if (err > eps) {
            if (pass) {
                std::printf("Mismatch at %lld: got=%f, ref=%f\n",
                            static_cast<long long>(i), got, refHost[i]);
            }
            pass = false;
        }
    }

    // ---- 8. 释放资源 ----
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    if (workspaceDeviceMem) {
        aclrtFree(workspaceDeviceMem);
    }
    aclrtFree(input0DeviceMem);
    aclrtFree(input1DeviceMem);
    aclrtFree(outputDeviceMem);
    aclnnOpExecutorDestroy(executor);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (pass) {
        std::printf("test pass (maxErr=%f)\n", maxErr);
        return 0;
    }
    std::printf("test fail (maxErr=%f)\n", maxErr);
    return -1;
}
