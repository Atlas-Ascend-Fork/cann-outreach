/**
 * @file test_inplacersqrt.cpp
 * @brief InplaceRsqrt 算子功能验证程序 (ACLNN C 接口)。
 *
 * 验证流程:
 *   1. 构造 4D float16 输入张量 (4D [2, 4, 16, 64], 总元素 8192, 可被 128 整除,
 *      取值范围 [0.01, 1.01), 均为正数);
 *   2. 调用构建自动生成的 ACLNN 接口 aclnnInplaceRsqrt, 输入/输出传入同一 GM
 *      地址, 验证 in-place 语义 (调用后输入内存被结果覆盖);
 *   3. 与 CPU 参考实现 1/sqrt(x) 逐元素对比 (容差见下);
 *   4. 全部通过打印 "TEST PASSED", 否则打印差异并返回非零。
 *
 * 编译: 见 scripts/build_test.sh
 * 运行: ./inplacersqrt_test
 *
 * 注意:
 *   - 接口签名以构建生成的头文件为准 (通常为 aclnn_inplacersqrt.h);
 *     若你的 CANN 版本生成的签名/头文件名略有差异, 请按生成结果微调本文件顶部
 *     include 与两个 aclnn 函数调用 (参数顺序: 输入, 输出, shape, dtype,
 *     workspace, workspaceSize, opExecutor / stream)。
 *   - Rsqrt(half) 硬件指令精度不满足"双千分之一"对比要求 (CANN 文档),
 *     故功能验证采用较宽容差 (kRelTol / kAbsTol)。
 */

#include <acl/acl.h>
#include <aclnn_inplacersqrt.h>  // 构建自动生成的 ACLNN 接口头文件

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// 测试 shape: 4D [N4, N3, N2, N1] = [2, 4, 16, 64], 总元素 8192 (128 的整数倍)
constexpr int64_t kShape[4] = {2, 4, 16, 64};
constexpr uint32_t kTotal = static_cast<uint32_t>(2 * 4 * 16 * 64);
constexpr size_t kByteSize = kTotal * sizeof(uint16_t);

// 容差: 输入 x 在 [0.01, 1.01), rsqrt(x) 在 [0.995, 10],
// half 精度约 3 位有效数字, 取相对 + 绝对混合容差。
constexpr float kRelTol = 2e-2f;
constexpr float kAbsTol = 1e-2f;

// ---------------- float <-> half (IEEE 754) host 侧转换 ----------------
// 避免依赖工具包 half 类型, 测试程序自包含。

uint16_t FloatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);  // 0/非规格化 -> 0 (测试输入不会落入该区间)
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // inf
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

float HalfToFloat(uint16_t h)
{
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t x = 0;
    if (exp == 0) {
        x = sign;  // 0/非规格化按 0 处理 (测试数据不落入该区间)
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// CPU 参考实现: 1 / sqrt(x)
inline float RefRsqrt(float x) { return 1.0f / std::sqrt(x); }

}  // namespace

int main()
{
    // ---------- 1. 设备初始化 ----------
    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::printf("FAIL: aclInit 失败\n");
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::printf("FAIL: aclrtSetDevice 失败\n");
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::printf("FAIL: aclrtCreateStream 失败\n");
        return 1;
    }

    // ---------- 2. 构造输入 (host): x_i = 0.01 + (i % 1000) / 1000 ----------
    std::vector<uint16_t> hostIn(kTotal);
    std::vector<float> ref(kTotal);
    for (uint32_t i = 0; i < kTotal; ++i) {
        const float x = 0.01f + static_cast<float>(i % 1000) / 1000.0f;  // [0.01, 1.01)
        hostIn[i] = FloatToHalf(x);
        ref[i] = RefRsqrt(HalfToFloat(hostIn[i]));  // 参考值基于 half 舍入后的输入
    }

    // ---------- 3. H2D ----------
    void *gmSelf = nullptr;
    if (aclrtMalloc(&gmSelf, kByteSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::printf("FAIL: aclrtMalloc 输入失败\n");
        return 1;
    }
    if (aclrtMemcpy(gmSelf, kByteSize, hostIn.data(), kByteSize, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        std::printf("FAIL: H2D 拷贝失败\n");
        return 1;
    }

    // ---------- 4. 调用算子 (in-place: 输入/输出同一 GM 地址) ----------
    void *workspace = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor *opExecutor = nullptr;
    aclnnStatus st = aclnnInplaceRsqrtGetWorkspace(gmSelf, gmSelf, kShape, kShape, ACL_FLOAT16, ACL_FLOAT16,
                                                   &workspace, &workspaceSize, &opExecutor);
    if (st != ACLNN_SUCCESS) {
        std::printf("FAIL: aclnnInplaceRsqrtGetWorkspace 失败, status=%d\n", static_cast<int>(st));
        return 1;
    }
    if (workspaceSize > 0) {
        if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::printf("FAIL: aclrtMalloc workspace 失败\n");
            return 1;
        }
    }
    st = aclnnInplaceRsqrt(workspace, workspaceSize, opExecutor, stream);
    if (st != ACLNN_SUCCESS) {
        std::printf("FAIL: aclnnInplaceRsqrt 执行失败, status=%d\n", static_cast<int>(st));
        return 1;
    }
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        std::printf("FAIL: aclrtSynchronizeStream 失败\n");
        return 1;
    }

    // ---------- 5. D2H + 逐元素对比 ----------
    std::vector<uint16_t> hostOut(kTotal);
    if (aclrtMemcpy(hostOut.data(), kByteSize, gmSelf, kByteSize, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        std::printf("FAIL: D2H 拷贝失败\n");
        return 1;
    }

    uint32_t badCount = 0;
    float maxDiff = 0.0f;
    for (uint32_t i = 0; i < kTotal; ++i) {
        const float got = HalfToFloat(hostOut[i]);
        const float expect = ref[i];
        const float diff = std::fabs(got - expect);
        maxDiff = (diff > maxDiff) ? diff : maxDiff;
        if (diff > kAbsTol + kRelTol * std::fabs(expect)) {
            ++badCount;
            if (badCount <= 5) {
                std::printf("  差异 @%u: input=%f, got=%f, expect=%f, diff=%f\n", i,
                            HalfToFloat(hostIn[i]), got, expect, diff);
            }
        }
    }

    // ---------- 6. 清理 ----------
    if (opExecutor != nullptr) {
        (void)aclOpExecutorDestroy(opExecutor);
    }
    if (workspace != nullptr) {
        (void)aclrtFree(workspace);
    }
    (void)aclrtFree(gmSelf);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();

    // ---------- 7. 结论 ----------
    std::printf("InplaceRsqrt 验证: shape=[2,4,16,64], 总元素=%u, 最大误差=%g\n", kTotal, maxDiff);
    if (badCount == 0) {
        std::printf("TEST PASSED: 全部 %u 个元素在容差 (rel=%.0e, abs=%.0e) 内, 且输入内存被 in-place 覆盖。\n",
                    kTotal, kRelTol, kAbsTol);
        return 0;
    }
    std::printf("TEST FAILED: %u / %u 个元素超出容差。\n", badCount, kTotal);
    return 1;
}
