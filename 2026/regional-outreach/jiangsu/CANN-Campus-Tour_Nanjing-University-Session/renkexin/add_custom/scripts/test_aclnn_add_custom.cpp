/**
 * @file test_aclnn_add_custom.cpp
 * @brief add_custom 算子 aclnn 单算子调用验证程序
 *
 * 验证内容：
 *   对 2 维 [N2, N1] 的 float16 张量 x、y，调用构建生成的
 *   aclnnAddCustom 接口计算 z = x + y，并将结果搬回 Host，
 *   与 Host 侧参考结果逐元素比对（按 float16 精度设定容差）。
 *
 * 编译与运行：见 scripts/run_test.sh
 *
 * 注意（版本适配区）：
 *   aclnn 接口头文件名、aclnn::Tensor 构造方式随 CANN 版本与
 *   算子包布局略有差异，本程序中标注 [版本适配] 的位置请按
 *   实际生成的接口调整；其余逻辑（内存/拷贝/调用/校验）通用。
 */
#include <acl/acl.h>

// [版本适配] 构建后生成的 aclnn 接口头文件（名称/路径随包布局调整）
#include "aclnn_add_custom.h"
#include "acl/tensor.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_ACL(expr)                                                     \
    do {                                                                    \
        aclStatus _st = (expr);                                             \
        if (_st != ACL_SUCCESS) {                                           \
            std::fprintf(stderr, "[ACL] %s failed, code=%d\n", #expr,      \
                         static_cast<int>(_st));                            \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

#define CHECK_ACLNN(expr)                                                   \
    do {                                                                    \
        aclnnStatus _st = (expr);                                           \
        if (_st != ACLNN_SUCCESS) {                                         \
            std::fprintf(stderr, "[ACLNN] %s failed, code=%d\n", #expr,     \
                         static_cast<int>(_st));                            \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

// ---------------------------------------------------------------------------
// 极简 float <-> fp16 转换（仅用于 Host 侧参考值构造与比对。
// 处理常见正常数范围，未实现非规格化数，对验证目的足够）
// ---------------------------------------------------------------------------
static inline uint16_t FloatToHalf(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);              // 下溢 -> 带符号 0
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);    // 上溢 -> inf
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline float HalfToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t x;
    if (exp == 0u) {
        x = sign;
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(float));
    return f;
}

int main(int argc, char **argv)
{
    // ---------- 配置：2 维 shape [N2, N1]，float16 ----------
    const int64_t N2 = (argc > 1) ? std::atoll(argv[1]) : 4;
    const int64_t N1 = (argc > 2) ? std::atoll(argv[2]) : 512;
    const int64_t total = N2 * N1;
    if (total <= 0) {
        std::fprintf(stderr, "[ERROR] 非法 shape\n");
        return 1;
    }
    std::printf("[INFO] add_custom 验证 shape=[%lld, %lld]，共 %lld 个元素 (float16)\n",
                static_cast<long long>(N2), static_cast<long long>(N1),
                static_cast<long long>(total));

    // ---------- Host 侧输入数据（fp16 以 uint16 存储） ----------
    std::vector<uint16_t> hX(total), hY(total), hZ(total), ref(total);
    for (int64_t i = 0; i < total; ++i) {
        // 构造 float16 可表示范围内的普通值（避免 inf/nan）
        float fx = static_cast<float>(i % 1000) * 0.01f - 5.0f;
        float fy = static_cast<float>((i % 777) - 388) * 0.01f;
        hX[i] = FloatToHalf(fx);
        hY[i] = FloatToHalf(fy);
        ref[i] = FloatToHalf(HalfToFloat(hX[i]) + HalfToFloat(hY[i]));
    }

    // ---------- acl 初始化 ----------
    CHECK_ACL(aclInit(nullptr));
    const int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ---------- 分配 device 内存 ----------
    const size_t bytes = static_cast<size_t>(total) * sizeof(uint16_t);
    void *devX = nullptr;
    void *devY = nullptr;
    void *devZ = nullptr;
    CHECK_ACL(aclrtMalloc(&devX, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devY, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&devZ, bytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // ---------- H2D ----------
    CHECK_ACL(aclrtMemcpy(devX, bytes, hX.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(devY, bytes, hY.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---------- 构造 acllntensor ----------
    // [版本适配] aclnn::Tensor 构造形式随 CANN 版本略有差异，
    // 以下为常见形式：Tensor(deviceAddr, shape, dtype, stride)
    const std::vector<int64_t> shape = {N2, N1};
    const std::vector<int64_t> stride = {N1, 1};
    const aclnn::Tensor xTensor(devX, shape, aclDataType::ACL_FLOAT16, stride);
    const aclnn::Tensor yTensor(devY, shape, aclDataType::ACL_FLOAT16, stride);
    const aclnn::Tensor zTensor(devZ, shape, aclDataType::ACL_FLOAT16, stride);

    // ---------- 查询 workspace ----------
    uint64_t workspaceSize = 0;
    void *workspace = nullptr;
    CHECK_ACLNN(aclnnAddCustomGetWorkspaceSize(&xTensor, &yTensor, &zTensor,
                                               &workspaceSize, nullptr));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // ---------- 执行算子 ----------
    CHECK_ACLNN(aclnnAddCustom(workspace, workspaceSize, &xTensor, &yTensor,
                               &zTensor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ---------- D2H ----------
    CHECK_ACL(aclrtMemcpy(hZ.data(), bytes, devZ, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    // ---------- 校验 z == x + y（float16 容差） ----------
    const float kTol = 1e-2f;  // float16 精度约 3 位十进制
    int64_t mismatches = 0;
    for (int64_t i = 0; i < total; ++i) {
        const float zz = HalfToFloat(hZ[i]);
        const float expect = HalfToFloat(ref[i]);
        if (std::fabs(zz - expect) > kTol) {
            if (mismatches < 8) {
                std::fprintf(stderr, "  mismatch@%lld: z=%f expect=%f\n",
                             static_cast<long long>(i), zz, expect);
            }
            ++mismatches;
        }
    }

    // ---------- 清理 ----------
    if (workspace != nullptr) {
        CHECK_ACL(aclrtFree(workspace));
    }
    CHECK_ACL(aclrtFree(devX));
    CHECK_ACL(aclrtFree(devY));
    CHECK_ACL(aclrtFree(devZ));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    if (mismatches > 0) {
        std::fprintf(stderr, "[FAIL] %lld / %lld 个元素不一致\n",
                     static_cast<long long>(mismatches), static_cast<long long>(total));
        return 1;
    }
    std::printf("[PASS] add_custom 验证通过：%lld 个元素全部满足 z == x + y\n",
                static_cast<long long>(total));
    return 0;
}
