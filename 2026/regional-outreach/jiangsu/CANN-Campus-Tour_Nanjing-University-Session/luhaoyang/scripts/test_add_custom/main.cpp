/**
 * @file main.cpp
 * @brief add_custom 算子测试程序（aclnn 单算子 API 调用 + golden 比对）
 *
 * 测试流程:
 *   1. 初始化 ACL 运行时（aclInit / aclrtSetDevice）
 *   2. 生成 2D [8, 2048] float16 测试数据 x、y
 *      （取值均为 0.5 的整数倍，在 float16 下精确可表示，
 *        其和亦精确可表示，因此逐元素比对可做到严格相等）
 *   3. 申请设备内存并 H2D 拷贝输入
 *   4. 调用 aclnnAddCustomGetWorkspaceSize / aclnnAddCustom 执行算子
 *   5. D2H 拷回输出 z，与 golden（x + y）逐元素比对
 *   6. 全部一致输出 PASS 并返回 0，否则输出失配统计并返回 1
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_add_custom.h"

// 测试数据形状: [N2, N1] = [8, 2048]（总元素数 16384，为 2048 的整数倍）
static constexpr int64_t kDim0 = 8;
static constexpr int64_t kDim1 = 2048;

// ---- 返回值检查宏 ---------------------------------------------------------------
#define CHECK_ACL(expr)                                                        \
    do {                                                                       \
        aclResult ret_ = (expr);                                               \
        if (ret_ != ACL_SUCCESS) {                                             \
            printf("[ERROR] %s (line %d) failed, ret=%d\n", #expr, __LINE__,   \
                   static_cast<int>(ret_));                                    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_ACLNN(expr)                                                      \
    do {                                                                       \
        aclnnStatus ret_ = (expr);                                             \
        if (ret_ != ACLNN_SUCCESS) {                                           \
            printf("[ERROR] %s (line %d) failed, ret=%d\n", #expr, __LINE__,   \
                   static_cast<int>(ret_));                                    \
            return 1;                                                          \
        }                                                                      \
    } while (0)

/**
 * @brief float -> float16 位模式转换
 *
 * 本程序测试数据（1.0~5.5 之间、步长 0.5）在 float16 下均精确可表示，
 * 直接截断尾数即可无误差。
 */
static uint16_t FloatToHalf(float f)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);  // 测试数据不含非规格化数
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

int main(int32_t argc, char *argv[])
{
    (void)argc;
    (void)argv;
    const size_t totalElems = static_cast<size_t>(kDim0) * static_cast<size_t>(kDim1);
    const size_t totalBytes = totalElems * sizeof(uint16_t);

    // ---- 1. 生成 Host 侧测试数据与 golden ---------------------------------------
    std::vector<uint16_t> xHost(totalElems);
    std::vector<uint16_t> yHost(totalElems);
    std::vector<uint16_t> golden(totalElems);
    for (size_t i = 0; i < totalElems; ++i) {
        float xv = 1.0f + static_cast<float>(i % 3) * 0.5f;  // 1.0 / 1.5 / 2.0
        float yv = 2.0f + static_cast<float>(i % 4) * 0.5f;  // 2.0 / 2.5 / 3.0 / 3.5
        xHost[i] = FloatToHalf(xv);
        yHost[i] = FloatToHalf(yv);
        golden[i] = FloatToHalf(xv + yv);  // 和仍在 0.5 步长上，float16 精确可表示
    }

    // ---- 2. ACL 初始化 -----------------------------------------------------------
    CHECK_ACL(aclInit(nullptr));
    const uint32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));

    // ---- 3. 申请设备内存并 H2D 拷贝 -----------------------------------------------
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, totalBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, totalBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zDev, totalBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, totalBytes, xHost.data(), totalBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDev, totalBytes, yHost.data(), totalBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 4. 创建 stream，调用 aclnnAddCustom 执行算子 -------------------------------
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    void *workspace = nullptr;
    size_t workspaceSize = 0;
    aclnnDataHandle executeHandle = nullptr;
    CHECK_ACLNN(aclnnAddCustomGetWorkspaceSize(xDev, yDev, zDev, &workspaceSize, &executeHandle));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACLNN(aclnnAddCustom(executeHandle, xDev, yDev, zDev, workspace, workspaceSize, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ---- 5. D2H 拷回结果并逐元素比对 -----------------------------------------------
    std::vector<uint16_t> zHost(totalElems);
    CHECK_ACL(aclrtMemcpy(zHost.data(), totalBytes, zDev, totalBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    size_t mismatch = 0;
    for (size_t i = 0; i < totalElems; ++i) {
        if (zHost[i] != golden[i]) {
            ++mismatch;
            if (mismatch <= 8) {
                printf("[MISMATCH] index=%zu expect=0x%04X got=0x%04X\n", i, golden[i], zHost[i]);
            }
        }
    }

    // ---- 6. 释放资源 -----------------------------------------------------------------
    aclrtFree(workspace);
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    // ---- 7. 输出结果 -------------------------------------------------------------------
    if (mismatch == 0) {
        printf("[PASS] add_custom 测试通过: %zu 个元素全部一致 (shape [8, 2048], float16, ND)\n", totalElems);
        return 0;
    }
    printf("[FAIL] add_custom 测试失败: %zu / %zu 个元素不一致\n", mismatch, totalElems);
    return 1;
}
