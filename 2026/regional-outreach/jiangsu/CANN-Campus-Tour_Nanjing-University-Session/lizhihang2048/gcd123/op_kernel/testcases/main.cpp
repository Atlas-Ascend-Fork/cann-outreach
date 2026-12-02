/**
 * Gcd123 算子 单算子 API（aclnn）Host 侧测试程序
 *
 * 前置条件（详见 README.md）：
 *   1. Linux + CANN 环境（已 source set_env.sh）；
 *   2. Gcd123 算子包已编译部署到 $ASCEND_OPP_PATH/vendors/customize；
 *   3. 头文件 aclnn_gcd123.h 由 msopgen 生成于 build_out/op_api/include。
 *
 * 测试内容：
 *   self  [2,1,3,4] x other [1,5,1,4] -> 广播出 out [2,5,3,4]（120 个元素）
 *   逐元素与 Host 参考实现（向零截断 + 欧几里得 GCD）对比，全部相等则 PASS。
 */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "half.h"
#include "aclnn_gcd123.h"  // msopgen 自动生成，若签名与本文不一致以生成文件为准

namespace {

constexpr int32_t kDeviceId = 0;

#define CHECK_ACL(call)                                                              \
    do {                                                                             \
        const aclError ret = (call);                                                 \
        if (ret != ACL_SUCCESS) {                                                    \
            std::printf("[ERROR] %s failed, ret=%d\n", #call, static_cast<int>(ret)); \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

#define CHECK_ACLNN(call)                                                            \
    do {                                                                             \
        const aclnnStatus ret = (call);                                              \
        if (ret != ACL_SUCCESS) {                                                    \
            std::printf("[ERROR] %s failed, ret=%d\n", #call, static_cast<int>(ret)); \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

// Host 参考实现：与 Kernel 语义一致（向零截断转 int32，绝对值后辗转相除）
int32_t HostGcd(int32_t a, int32_t b)
{
    uint32_t ua = (a < 0) ? (static_cast<uint32_t>(0) - static_cast<uint32_t>(a))
                          : static_cast<uint32_t>(a);
    uint32_t ub = (b < 0) ? (static_cast<uint32_t>(0) - static_cast<uint32_t>(b))
                          : static_cast<uint32_t>(b);
    while (ub != 0) {
        const uint32_t r = ua % ub;
        ua = ub;
        ub = r;
    }
    return static_cast<int32_t>(ua);
}

}  // namespace

int main()
{
    // ---- shape 定义：self=[2,1,3,4], other=[1,5,1,4], out=broadcast=[2,5,3,4] ----
    const std::vector<int64_t> selfShape = {2, 1, 3, 4};
    const std::vector<int64_t> otherShape = {1, 5, 1, 4};
    const std::vector<int64_t> outShape = {2, 5, 3, 4};
    const size_t selfSize = 2 * 1 * 3 * 4;    // 24
    const size_t otherSize = 1 * 5 * 1 * 4;   // 20
    const size_t outSize = 2 * 5 * 3 * 4;     // 120

    // ---- Host 侧准备输入（确定性整数，覆盖 0、负数场景）----
    std::vector<half> selfH(selfSize);
    std::vector<half> otherH(otherSize);
    for (size_t i = 0; i < selfSize; ++i) {
        selfH[i] = half(static_cast<float>((i * 7) % 64 + 1));      // 1..64
    }
    for (size_t i = 0; i < otherSize; ++i) {
        otherH[i] = half(static_cast<float>((i * 11) % 48 + 2));    // 2..49
    }
    selfH[0] = half(0.0f);        // gcd(0, b) = |b|
    otherH[0] = half(12.0f);
    selfH[1] = half(-12.0f);      // 负数取绝对值
    otherH[1] = half(18.0f);
    selfH[2] = half(0.0f);        // gcd(0, 0) = 0
    otherH[2] = half(0.0f);

    // ---- 计算 Host 侧期望结果（按广播规则索引）----
    std::vector<half> expectH(outSize);
    for (size_t o = 0; o < outSize; ++o) {
        const int64_t d3 = o % 4;
        const int64_t d2 = (o / 4) % 3;
        const int64_t d1 = (o / 12) % 5;
        const int64_t d0 = o / 60;
        const size_t si = static_cast<size_t>(d0 * 12 + d2 * 4 + d3);  // self 的 d1 维广播自 0
        const size_t oi = static_cast<size_t>(d1 * 4 + d3);            // other 的 d0/d2 维广播
        const int32_t a = static_cast<int32_t>(static_cast<float>(selfH[si]));
        const int32_t b = static_cast<int32_t>(static_cast<float>(otherH[oi]));
        expectH[o] = half(static_cast<float>(HostGcd(a, b)));
    }

    // ---- acl 初始化 ----
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(kDeviceId));
    aclStream stream = nullptr;
    CHECK_ACL(aclrtMallocStream(&stream));

    // ---- 分配设备内存并 H2D ----
    void *selfDev = nullptr;
    void *otherDev = nullptr;
    void *outDev = nullptr;
    CHECK_ACL(aclrtMalloc(&selfDev, selfSize * sizeof(half), ACL_MEMORY_HBM));
    CHECK_ACL(aclrtMalloc(&otherDev, otherSize * sizeof(half), ACL_MEMORY_HBM));
    CHECK_ACL(aclrtMalloc(&outDev, outSize * sizeof(half), ACL_MEMORY_HBM));
    CHECK_ACL(aclrtMemcpy(selfDev, selfSize * sizeof(half), selfH.data(),
                          selfSize * sizeof(half), aclMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(otherDev, otherSize * sizeof(half), otherH.data(),
                          otherSize * sizeof(half), aclMemcpyKind::ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 构造 aclTensor（shape / dtype=float16 / format=ND）----
    aclTensorDesc *selfDesc =
        aclCreateTensorDesc(selfShape.data(), 4, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_ND);
    aclTensorDesc *otherDesc =
        aclCreateTensorDesc(otherShape.data(), 4, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_ND);
    aclTensorDesc *outDesc =
        aclCreateTensorDesc(outShape.data(), 4, aclDataType::ACL_FLOAT16, aclFormat::ACL_FORMAT_ND);
    aclTensor *self = aclCreateTensor(selfDesc, selfDev, selfSize * sizeof(half), selfSize * sizeof(half));
    aclTensor *other =
        aclCreateTensor(otherDesc, otherDev, otherSize * sizeof(half), otherSize * sizeof(half));
    aclTensor *out = aclCreateTensor(outDesc, outDev, outSize * sizeof(half), outSize * sizeof(half));

    // ---- aclnn 两段式调用：先推理 workspace 大小，再执行 ----
    void *workspace = nullptr;
    uint64_t workspaceSize = 0;
    CHECK_ACLNN(aclnnGcd123(self, other, out, workspace, workspaceSize));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEMORY_HBM));
    }
    CHECK_ACLNN(aclnnGcd123(self, other, out, workspace, workspaceSize, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ---- D2H 并对比 ----
    std::vector<half> outH(outSize);
    CHECK_ACL(aclrtMemcpy(outH.data(), outSize * sizeof(half), outDev,
                          outSize * sizeof(half), aclMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST));

    int32_t mismatch = 0;
    for (size_t i = 0; i < outSize; ++i) {
        const float got = static_cast<float>(outH[i]);
        const float expect = static_cast<float>(expectH[i]);
        if (got != expect) {
            if (mismatch < 8) {
                std::printf("  MISMATCH @%zu: got=%.2f expect=%.2f\n", i, got, expect);
            }
            ++mismatch;
        }
    }

    std::printf("out shape: [2,5,3,4], 前 8 个结果: ");
    for (int32_t i = 0; i < 8; ++i) {
        std::printf("%.0f ", static_cast<float>(outH[i]));
    }
    std::printf("\n");
    if (mismatch == 0) {
        std::printf("PASS: %zu 个元素全部与 Host 参考实现一致\n", outSize);
    } else {
        std::printf("FAIL: %d / %zu 个元素不一致\n", mismatch, outSize);
    }

    // ---- 清理 ----
    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclDestroyTensorDesc(selfDesc);
    aclDestroyTensorDesc(otherDesc);
    aclDestroyTensorDesc(outDesc);
    aclrtFree(selfDev);
    aclrtFree(otherDev);
    aclrtFree(outDev);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFreeStream(stream);
    aclrtResetDevice(kDeviceId);
    aclFinalize();

    return (mismatch == 0) ? 0 : 2;
}
