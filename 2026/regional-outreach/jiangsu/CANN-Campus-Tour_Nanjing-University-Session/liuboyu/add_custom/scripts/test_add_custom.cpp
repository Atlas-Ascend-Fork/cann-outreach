/**
 * @file test_add_custom.cpp
 * @brief add_custom 算子功能验证程序（aclnn 接口）。
 *
 * 验证流程：
 *   1. aclInit 初始化、设置设备、创建 stream；
 *   2. 在 Host 生成 float16 输入张量 x、y（shape [N2, N1]），并拷贝到 Device；
 *   3. 分配输出 z 的 Device 内存；
 *   4. aclnnAddCustomGetWorkspaceSize 计算 workspace 大小并获取 executor；
 *   5. aclnnAddCustomExecute 启动核函数执行 z = x + y；
 *   6. 同步后将 z 拷回 Host，与 CPU 参考结果（x + y）逐元素比较；
 *   7. 打印 PASS / FAIL，返回相应退出码（0 通过，1 失败）。
 *
 * 前置条件：
 *   - 算子已编译并部署（$ASCEND_OPP_PATH/vendors/customize/ 下有 op_api 头文件与库）；
 *   - 已激活 CANN 环境（source .../set_env.sh）；
 *   - 已按 scripts/build_test.sh 编译本程序。
 *
 * 用法：
 *   ./test_add_custom [N2] [N1]
 *   默认 N2=2, N1=8192（共 16384 元素，满足核函数 Tiling 对齐约束）。
 *
 * 对齐约束（与核函数 STATIC_TILE_LENGTH / Host NUM_BLOCKS、TILE_NUM 配套）：
 *   totalLength / NUM_BLOCKS(8) / TILE_NUM(8) / BUFFER_NUM(2) == STATIC_TILE_LENGTH(128)
 *   => totalLength 需等于 16384。若自定义 N2*N1 不满足，可能触发核函数断言。
 */
#include <acl/acl.h>
#include <aclnn_add_custom.h>  // 算子包生成的 aclnn 接口（含 aclnnAddCustom*）

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// =============================================================================
// float16 <-> float32 转换（round-to-nearest-even）
// =============================================================================
static inline float half_to_float(uint16_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            int e = 127 - 15 + 1;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            f = sign | (static_cast<uint32_t>(e) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);  // inf / nan
    } else {
        f = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static inline uint16_t float_to_half(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(float));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;

    if (exp == 0xFFu) {  // inf / nan
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }

    const uint32_t m = mant | 0x800000u;
    const int e = static_cast<int>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // 上溢 -> inf
    }
    if (e <= 0) {
        if (e < -10) {
            return static_cast<uint16_t>(sign);  // 下溢 -> 0
        }
        const uint32_t shift = 14u - static_cast<uint32_t>(e);
        const uint32_t rounded = (m + (1u << (shift - 1u))) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t h = static_cast<uint32_t>(e) << 10;
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
    }
    if (hm >= 0x400u) {
        hm = 0u;
        h += 1u;
        if ((h >> 10) >= 31u) {
            h = 31u << 10;
        }
    }
    return static_cast<uint16_t>(sign | h | hm);
}

// =============================================================================
// 小工具：检查 ACL 调用
// =============================================================================
#define CHECK_ACL(expr)                                                       \
    do {                                                                      \
        const aclError _err = (expr);                                         \
        if (_err != ACL_SUCCESS) {                                            \
            std::fprintf(stderr, "[ACL] %s failed: %d\n", #expr, (int)_err);  \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

int main(int argc, char **argv)
{
    // 解析 shape：默认 [2, 8192]
    int64_t n2 = 2;
    int64_t n1 = 8192;
    if (argc >= 3) {
        n2 = std::atoll(argv[1]);
        n1 = std::atoll(argv[2]);
    }
    if (n2 <= 0 || n1 <= 0) {
        std::fprintf(stderr, "Invalid shape: N2=%lld N1=%lld\n",
                     static_cast<long long>(n2), static_cast<long long>(n1));
        return 1;
    }
    const int64_t totalLength = n2 * n1;
    const int64_t byteSize = totalLength * static_cast<int64_t>(sizeof(uint16_t));

    std::printf("[test] add_custom  shape=[%lld, %lld]  totalLength=%lld  dtype=float16\n",
                static_cast<long long>(n2), static_cast<long long>(n1),
                static_cast<long long>(totalLength));

    // ------------------------------------------------------------------
    // 1. ACL 初始化
    // ------------------------------------------------------------------
    CHECK_ACL(aclInit(nullptr));
    int devId = 0;
    CHECK_ACL(aclrtSetDevice(devId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ------------------------------------------------------------------
    // 2. Host 生成 float16 输入 x、y，并计算 CPU 参考结果 z_ref
    // ------------------------------------------------------------------
    std::vector<uint16_t> xH(totalLength), yH(totalLength), zRefH(totalLength);
    std::srand(20261129u);
    for (int64_t i = 0; i < totalLength; i++) {
        const float fx = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 20.0f;
        const float fy = (static_cast<float>(std::rand()) / RAND_MAX - 0.5f) * 20.0f;
        xH[i] = float_to_half(fx);
        yH[i] = float_to_half(fy);
        zRefH[i] = float_to_half(half_to_float(xH[i]) + half_to_float(yH[i]));
    }

    // ------------------------------------------------------------------
    // 3. 分配 Device 内存并拷贝输入
    // ------------------------------------------------------------------
    void *xDev = nullptr, *yDev = nullptr, *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, static_cast<size_t>(byteSize), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, static_cast<size_t>(byteSize), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&zDev, static_cast<size_t>(byteSize), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, static_cast<size_t>(byteSize), xH.data(),
                          static_cast<size_t>(byteSize), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(yDev, static_cast<size_t>(byteSize), yH.data(),
                          static_cast<size_t>(byteSize), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemSet(zDev, static_cast<size_t>(byteSize), 0, static_cast<size_t>(byteSize)));

    // ------------------------------------------------------------------
    // 4. 构造 aclTensor（ND，float16，连续 strides）
    // ------------------------------------------------------------------
    const int32_t dims = 2;
    const int64_t shape[2] = {n2, n1};
    const int64_t strides[2] = {n1, 1};
    const aclFormat format = ACL_FORMAT_ND;
    const aclDataType dtype = ACL_FLOAT16;
    const int64_t dataByteSize = byteSize;
    const aclMemLayout layout = ACL_MEMROW_LAYOUT;

    aclTensor *xTensor = aclCreateTensor(xDev, "x", dims, shape, strides, format, dtype,
                                         dataByteSize, dataByteSize, layout);
    aclTensor *yTensor = aclCreateTensor(yDev, "y", dims, shape, strides, format, dtype,
                                         dataByteSize, dataByteSize, layout);
    aclTensor *zTensor = aclCreateTensor(zDev, "z", dims, shape, strides, format, dtype,
                                         dataByteSize, dataByteSize, layout);
    if (xTensor == nullptr || yTensor == nullptr || zTensor == nullptr) {
        std::fprintf(stderr, "[test] aclCreateTensor failed\n");
        return 1;
    }

    // ------------------------------------------------------------------
    // 5. aclnn 两段式接口：GetWorkspaceSize -> Execute
    // ------------------------------------------------------------------
    void *workspace = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    const aclnnStatus wsRet = aclnnAddCustomGetWorkspaceSize(xTensor, yTensor, zTensor,
                                                             &workspace, &workspaceSize, &executor);
    if (wsRet != ACLNN_SUCCESS) {
        std::fprintf(stderr, "[test] aclnnAddCustomGetWorkspaceSize failed: %d\n", (int)wsRet);
        return 1;
    }
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, static_cast<size_t>(workspaceSize),
                              ACL_MEM_MALLOC_HUGE_FIRST));
    }

    const aclnnStatus execRet = aclnnAddCustomExecute(executor, stream);
    if (execRet != ACLNN_SUCCESS) {
        std::fprintf(stderr, "[test] aclnnAddCustomExecute failed: %d\n", (int)execRet);
        return 1;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ------------------------------------------------------------------
    // 6. 拷回 z 并逐元素与 CPU 参考比较
    // ------------------------------------------------------------------
    std::vector<uint16_t> zH(totalLength);
    CHECK_ACL(aclrtMemcpy(zH.data(), static_cast<size_t>(byteSize), zDev,
                          static_cast<size_t>(byteSize), ACL_MEMCPY_DEVICE_TO_HOST));

    int64_t mismatch = 0;
    float maxAbsDiff = 0.0f;
    for (int64_t i = 0; i < totalLength; i++) {
        const float a = half_to_float(zH[i]);
        const float b = half_to_float(zRefH[i]);
        const float d = std::fabs(a - b);
        if (d > maxAbsDiff) {
            maxAbsDiff = d;
        }
        // float16 精度下允许 1e-2 的绝对误差
        if (d > 1e-2f) {
            if (mismatch < 8) {
                std::fprintf(stderr, "[test] mismatch @%lld: dev=%f ref=%f\n",
                             static_cast<long long>(i), a, b);
            }
            mismatch++;
        }
    }

    // ------------------------------------------------------------------
    // 7. 释放资源
    // ------------------------------------------------------------------
    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(zTensor);
    if (executor != nullptr) {
        aclOpExecutorDestroy(executor);
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(xDev);
    aclrtFree(yDev);
    aclrtFree(zDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();

    // ------------------------------------------------------------------
    // 8. 打印结果
    // ------------------------------------------------------------------
    if (mismatch == 0) {
        std::printf("[test] PASS  (maxAbsDiff=%.6f, checked %lld elements)\n",
                    maxAbsDiff, static_cast<long long>(totalLength));
        return 0;
    }
    std::printf("[test] FAIL  (mismatch=%lld / %lld, maxAbsDiff=%.6f)\n",
                static_cast<long long>(mismatch), static_cast<long long>(totalLength),
                maxAbsDiff);
    return 1;
}
