/*!
 * \file test_aclnn_relu.cpp
 * \brief 通过 aclnn 单算子 API 调用自定义 Relu 算子并验证计算正确性。
 *
 * 输入: 4D shape [2, 2, 4, 4096]（共 65536 元素），float16，ND 格式，取值 [-1, 1)
 * 校验: 逐元素验证 y == max(0, x)（Relu 对 float16 无舍入，可做精确比较）
 *
 * 前置条件:
 *   1. Relu 算子 run 包已编译并安装: ./build/custom_opp_*.run
 *      （部署到 $ASCEND_OPP_PATH/vendors/customize/op_api 与 op_impl）
 *   2. 已设置 LD_LIBRARY_PATH 包含 op_api/lib:
 *      export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
 *
 * 编译（独立工程，需算子包已安装）:
 *   cmake -S examples -B examples/build
 *   cmake --build examples/build
 */
#include <acl/acl.h>
#include <aclnn_relu.h>  // 自定义算子安装后的 aclnn 头文件（位于 op_api/include 根目录）

#include <cstdint>
#include <cstdio>

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define CHECK_ACL(expr) \
    do { \
        aclError ret_ = (expr); \
        if (ret_ != ACL_SUCCESS) { \
            printf("[FAIL] %s 失败, err = %d\n", #expr, ret_); \
            return -1; \
        } \
    } while (0)

int32_t main()
{
    constexpr int32_t DEVICE_ID = 0;
    // 4D shape [N4, N3, N2, N1]，float16，ND
    constexpr int64_t SHAPE[4] = {2, 2, 4, 4096};
    constexpr int64_t STRIDES[4] = {2 * 4 * 4096, 4 * 4096, 4096, 1};
    const int64_t totalSize = 2 * 2 * 4 * 4096;  // 65536 元素
    const size_t byteSize = static_cast<size_t>(totalSize) * sizeof(aclFloat16);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(DEVICE_ID));
    aclrtContext *context = nullptr;
    CHECK_ACL(aclrtCreateContext(&context, DEVICE_ID));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 分配 Host / Device 内存
    uint8_t *xHost = nullptr;
    uint8_t *yHost = nullptr;
    uint8_t *xDev = nullptr;
    uint8_t *yDev = nullptr;
    CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&xHost), byteSize));
    CHECK_ACL(aclrtMallocHost(reinterpret_cast<void **>(&yHost), byteSize));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&xDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(reinterpret_cast<void **>(&yDev), byteSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 初始化输入：[-1, 1) 内均匀分布，覆盖正负值
    for (int64_t i = 0; i < totalSize; ++i) {
        float v = static_cast<float>(i % 100) / 50.0f - 1.0f;
        reinterpret_cast<aclFloat16 *>(xHost)[i] = aclFloatToFloat16(v);
    }
    CHECK_ACL(aclrtMemcpy(xDev, byteSize, xHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE));

    // 构造 aclTensor 描述（输入 x / 输出 y）
    aclTensor *xDesc = nullptr;
    aclTensor *yDesc = nullptr;
    CHECK_ACL(aclCreateTensor(&xDesc, SHAPE, 4, totalSize, ACL_FLOAT16, STRIDES, 4, ACL_FORMAT_ND,
                              xDev, byteSize, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclCreateTensor(&yDesc, SHAPE, 4, totalSize, ACL_FLOAT16, STRIDES, 4, ACL_FORMAT_ND,
                              yDev, byteSize, byteSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 两段式调用: GetWorkspaceSize -> Relu
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;
    void *workspace = nullptr;
    CHECK_ACL(aclnnReluGetWorkspaceSize(xDesc, yDesc, &executor, &workspaceSize));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACL(aclnnRelu(workspace, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 拷回 Host 并逐元素校验
    CHECK_ACL(aclrtMemcpy(yHost, byteSize, yDev, byteSize, ACL_MEMCPY_DEVICE_TO_HOST));
    int64_t errorCount = 0;
    for (int64_t i = 0; i < totalSize; ++i) {
        const float inVal = aclFloat16ToFloat(reinterpret_cast<aclFloat16 *>(xHost)[i]);
        const float outVal = aclFloat16ToFloat(reinterpret_cast<aclFloat16 *>(yHost)[i]);
        const float expected = inVal > 0.0f ? inVal : 0.0f;
        if (outVal != expected) {
            ++errorCount;
        }
    }

    printf("input : ");
    for (int64_t i = 0; i < 8; ++i) {
        printf("%f ", aclFloat16ToFloat(reinterpret_cast<aclFloat16 *>(xHost)[i]));
    }
    printf("\noutput: ");
    for (int64_t i = 0; i < 8; ++i) {
        printf("%f ", aclFloat16ToFloat(reinterpret_cast<aclFloat16 *>(yHost)[i]));
    }
    printf("\n");

    if (errorCount == 0) {
        printf("[PASS] Relu 输出与期望 y = max(0, x) 一致，共 %lld 个元素\n",
               static_cast<long long>(totalSize));
    } else {
        printf("[FAIL] %lld 个元素与期望不一致\n", static_cast<long long>(errorCount));
    }

    // 释放资源
    aclDestroyTensor(yDesc);
    aclDestroyTensor(xDesc);
    CHECK_RET(executor == nullptr || aclOpExecutorDestroy(executor) == ACL_SUCCESS, return -1);
    if (workspace != nullptr) {
        CHECK_ACL(aclrtFree(workspace));
    }
    CHECK_ACL(aclrtFree(xDev));
    CHECK_ACL(aclrtFree(yDev));
    CHECK_ACL(aclrtFreeHost(xHost));
    CHECK_ACL(aclrtFreeHost(yHost));
    CHECK_ACL(aclrtSynchronizeDevice());
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtDestroyContext(context));
    CHECK_ACL(aclrtResetDevice(DEVICE_ID));
    CHECK_ACL(aclFinalize());

    return errorCount == 0 ? 0 : 1;
}
