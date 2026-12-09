/**
 * @file test_add_custom.cpp
 * @brief add_custom 算子 aclnn 单算子调用示例（端到端精度验证）。
 *
 * 依赖：
 *  - 已编译并安装 add_custom 算子包；
 *  - 编译工程时由 npu_op_code_gen 生成的头文件 aclnnAddCustom.h
 *    （含 aclnnAddCustom / aclnnAddCustomGetWorkspaceSize）。
 *
 * 编译提示（需在 CANN 环境中）：
 *  - include 路径加入生成产物中的 aclnn 头文件目录与 acl 头文件目录；
 *  - 链接 libcust_opapi.so 与 acl 库；
 *  - 若 acl 张量 / aclnn API 名称与本机 CANN 版本略有差异，按报错微调即可。
 */
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnnAddCustom.h"

namespace {
constexpr int32_t N2 = 8;
constexpr int32_t N1 = 2048;
constexpr uint64_t SIZE = static_cast<uint64_t>(N2) * N1;
constexpr float EPS = 1e-2f;  // float16 精度容差
}  // namespace

#define CHECK_ACL(cond)                                                   \
    do {                                                                  \
        aclError ret_ = (cond);                                           \
        if (ret_ != ACL_SUCCESS) {                                        \
            std::cerr << "[ACL error] " << #cond << " => " << ret_        \
                      << std::endl;                                       \
            return 1;                                                     \
        }                                                                 \
    } while (0)

int32_t main()
{
    // 1. 初始化
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // 2. 准备 host 输入数据（float16）
    std::vector<aclFloat16> xHost(SIZE), yHost(SIZE);
    for (uint64_t i = 0; i < SIZE; ++i) {
        xHost[i] = static_cast<aclFloat16>(static_cast<float>(i % 100) * 0.1f);
        yHost[i] = static_cast<aclFloat16>(static_cast<float>(i % 50) * 0.2f);
    }

    const uint64_t byteSize = SIZE * sizeof(aclFloat16);
    const std::vector<int64_t> shape{N2, N1};
    const uint64_t stride = static_cast<uint64_t>(N1);
    const std::vector<int64_t> format{ACL_FORMAT_ND};

    // 3. 申请 device 内存并拷贝输入
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, byteSize, aclrtMallocHugeFirst));
    CHECK_ACL(aclrtMalloc(&yDev, byteSize, aclrtMallocHugeFirst));
    CHECK_ACL(aclrtMalloc(&zDev, byteSize, aclrtMallocHugeFirst));
    CHECK_ACL(aclrtMemcpy(xDev, byteSize, xHost.data(), byteSize, aclrtMemcpyHostToDevice));
    CHECK_ACL(aclrtMemcpy(yDev, byteSize, yHost.data(), byteSize, aclrtMemcpyHostToDevice));

    // 4. 由 device 指针与 shape 创建 aclnnTensor
    auto *xTensor = aclCreateTensor(xDev, shape, stride, ACL_FLOAT16, format);
    auto *yTensor = aclCreateTensor(yDev, shape, stride, ACL_FLOAT16, format);
    auto *zTensor = aclCreateTensor(zDev, shape, stride, ACL_FLOAT16, format);
    if (xTensor == nullptr || yTensor == nullptr || zTensor == nullptr) {
        std::cerr << "[Failed] create aclnnTensor" << std::endl;
        return 1;
    }

    // 5. 申请 workspace 并执行算子
    void *workspaceDesc = nullptr;
    CHECK_ACL(aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor, &workspaceDesc));
    const uint64_t workspaceSize = aclGetWorkspaceSize(workspaceDesc);
    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, aclrtMallocHugeFirst));
    }
    CHECK_ACL(aclnnAddCustom(xTensor, yTensor, zTensor, workspace, workspaceSize, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 6. 回传结果并与 CPU golden 比对
    std::vector<aclFloat16> zHost(SIZE);
    CHECK_ACL(aclrtMemcpy(zHost.data(), byteSize, zDev, byteSize, aclrtMemcpyDeviceToHost));

    bool pass = true;
    for (uint64_t i = 0; i < SIZE; ++i) {
        const float expect = static_cast<float>(xHost[i]) + static_cast<float>(yHost[i]);
        const float got = static_cast<float>(zHost[i]);
        if (std::abs(expect - got) > EPS) {
            pass = false;
            std::cerr << "[Mismatch] idx " << i << " expect " << expect
                      << " got " << got << std::endl;
            break;
        }
    }
    std::cout << (pass ? "[Success]" : "[Failed]")
              << " add_custom 精度验证（z = x + y, float16, ND）" << std::endl;

    // 7. 释放资源
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    if (workspace != nullptr) {
        (void)aclrtFree(workspace);
    }
    (void)aclrtFree(xDev);
    (void)aclrtFree(yDev);
    (void)aclrtFree(zDev);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();

    return pass ? 0 : 1;
}
