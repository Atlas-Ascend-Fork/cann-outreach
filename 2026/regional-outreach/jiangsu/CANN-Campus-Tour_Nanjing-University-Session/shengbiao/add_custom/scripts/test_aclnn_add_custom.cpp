// add_custom 算子 aclnn 调用与验证测试
// 算子功能: z = x + y（逐元素加法）
// 数据类型: float16    数据格式: ND    形状: 2维 [N2, N1]
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "acl/acl.h"
#include "aclnn_add_custom.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

// 2维形状 [N2, N1]，总元素数 4096，可被 128(8核×8块×2缓冲) 整除
static const int64_t N2 = 4;
static const int64_t N1 = 1024;
// float16 精度下的比较容差
static const float TOL = 0.01f;

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// float32 -> float16（简化转换，无舍入；测试值域 [-1, 1) 足够）
static uint16_t FloatToHalf(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

// float16 -> float32
static float HalfToFloat(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h >> 15) & 0x1) << 31;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign; // 0 / 次正规数按 0 处理（期望值同样基于已上载的 half 值计算，不影响正确性）
    } else if (exp == 31) {
        bits = sign | 0x7F800000 | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// 在 host 生成 half 输入数据并上载，创建 aclTensor
static int MakeInputTensor(const std::vector<uint16_t>& halfData,
                           const std::vector<int64_t>& shape,
                           aclDataType dataType,
                           void** deviceAddr,
                           aclTensor** tensor)
{
    int64_t elemCount = GetShapeSize(shape);
    int64_t size = elemCount * sizeof(uint16_t);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, halfData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> shape = {N2, N1};
    int64_t elemCount = GetShapeSize(shape);
    int64_t size = elemCount * sizeof(uint16_t);

    // 生成随机输入 x、y（固定种子，值域 [-1, 1)），期望值基于实际上传的 half 值计算
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> xHalf(elemCount), yHalf(elemCount);
    std::vector<float> xExp(elemCount), yExp(elemCount);
    for (int64_t i = 0; i < elemCount; i++) {
        xHalf[i] = FloatToHalf(dist(rng));
        yHalf[i] = FloatToHalf(dist(rng));
        xExp[i] = HalfToFloat(xHalf[i]);
        yExp[i] = HalfToFloat(yHalf[i]);
    }

    LOG_PRINT("[INFO] add_custom test: shape=[%lld, %lld], dtype=float16, format=ND, elems=%lld\n",
              (long long)N2, (long long)N1, (long long)elemCount);

    // 构造输入 x、y 与输出 z
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    aclTensor* z = nullptr;
    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* zDeviceAddr = nullptr;

    ret = MakeInputTensor(xHalf, shape, aclDataType::ACL_FLOAT16, &xDeviceAddr, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = MakeInputTensor(yHalf, shape, aclDataType::ACL_FLOAT16, &yDeviceAddr, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    {
        std::vector<uint16_t> zHalf(elemCount, 0);
        ret = MakeInputTensor(zHalf, shape, aclDataType::ACL_FLOAT16, &zDeviceAddr, &z);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    // aclnnAddCustom 第一段接口：获取 workspace 大小并生成执行器
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnAddCustomGetWorkspaceSize(x, y, z, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnAddCustomGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // aclnnAddCustom 第二段接口：执行算子
    ret = aclnnAddCustom(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnAddCustom failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 回拷结果 z
    std::vector<uint8_t> zBytes(size);
    ret = aclrtMemcpy(zBytes.data(), size, zDeviceAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H failed. ERROR: %d\n", ret); return ret);
    std::vector<uint16_t> zHalf(elemCount);
    memcpy(zHalf.data(), zBytes.data(), size);

    // 逐元素比对 z 与 x + y
    int64_t failNum = 0;
    for (int64_t i = 0; i < elemCount; i++) {
        float expected = xExp[i] + yExp[i];
        float actual = HalfToFloat(zHalf[i]);
        float diff = actual - expected;
        if (diff < 0) diff = -diff;
        if (diff > TOL) {
            if (failNum < 10) {
                LOG_PRINT("[MISMATCH] idx=%lld expected=%f actual=%f\n", (long long)i, expected, actual);
            }
            failNum++;
        }
    }

    // 释放资源
    aclDestroyTensor(x);
    aclrtFree(xDeviceAddr);
    aclDestroyTensor(y);
    aclrtFree(yDeviceAddr);
    aclDestroyTensor(z);
    aclrtFree(zDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclOpExecutorDestroy(executor);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (failNum == 0) {
        LOG_PRINT("[PASS] add_custom: all %lld elements match (z = x + y, tol=%f)\n", (long long)elemCount, TOL);
        return 0;
    }
    LOG_PRINT("[FAIL] add_custom: %lld / %lld elements mismatch\n", (long long)failNum, (long long)elemCount);
    return 1;
}
