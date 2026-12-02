#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_sqrt.h"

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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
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


static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto elemCount = GetShapeSize(shape);
    int64_t elemSize = sizeof(T);
    switch (dataType) {
        case aclDataType::ACL_FLOAT16:
        case aclDataType::ACL_BF16:
        case aclDataType::ACL_INT16:
        case aclDataType::ACL_UINT16:
            elemSize = 2;
            break;
        case aclDataType::ACL_INT8:
        case aclDataType::ACL_UINT8:
        case aclDataType::ACL_BOOL:
            elemSize = 1;
            break;
        case aclDataType::ACL_INT64:
        case aclDataType::ACL_UINT64:
        case aclDataType::ACL_DOUBLE:
            elemSize = 8;
            break;
        default:
            break;
    }
    auto size = elemCount * elemSize;
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> convBuf(size);
    if (dataType == aclDataType::ACL_FLOAT16) {
        for (int64_t i = 0; i < elemCount; i++) {
            uint16_t h = FloatToHalf(static_cast<float>(hostData[i]));
            memcpy(convBuf.data() + i * 2, &h, 2);
        }
    } else if (dataType == aclDataType::ACL_BF16) {
        for (int64_t i = 0; i < elemCount; i++) {
            uint16_t b = FloatToBFloat16(static_cast<float>(hostData[i]));
            memcpy(convBuf.data() + i * 2, &b, 2);
        }
    } else if (dataType == aclDataType::ACL_DOUBLE) {
        for (int64_t i = 0; i < elemCount; i++) {
            double d = static_cast<double>(hostData[i]);
            memcpy(convBuf.data() + i * 8, &d, 8);
        }
    } else {
        auto copySize = std::min((int64_t)(elemCount * sizeof(T)), size);
        memcpy(convBuf.data(), hostData.data(), copySize);
    }
    ret = aclrtMemcpy(*deviceAddr, size, convBuf.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    if (*tensor == nullptr) {
        // 外部 C 接口可能返回空指针，必须在调用点报错并回收设备内存
        LOG_PRINT("[ERROR] aclCreateTensor failed\n");
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return -1;
    }
    return 0;
}

int main()
{
    constexpr int32_t deviceId = 0;
    constexpr float TOLERANCE = 1e-5f;
    int32_t exitCode = 0;
    aclrtStream stream = nullptr;
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    int64_t mismatch = 0;

    int ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    // 构造输入 tensor：使用非常量数据，覆盖 0、小数与较大值，避免常量输入弱化校验
    std::vector<int64_t> xShape = {8, 2048};
    std::vector<int64_t> yShape = xShape;
    int64_t elemCount = GetShapeSize(xShape);
    std::vector<float> xHostData(elemCount, 0.0f);
    std::vector<float> yHostData(elemCount, 0.0f);
    std::vector<float> yResult(elemCount, 0.0f);
    for (int64_t i = 0; i < elemCount; i++) {
        xHostData[i] = static_cast<float>(i % 4096) * 0.25f;
    }

    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("create input tensor failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    // 构造输出 tensor
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("create output tensor failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    // 调用 aclnnSqrtGetWorkspaceSize 第一段接口
    ret = aclnnSqrtGetWorkspaceSize(x, y, &workspaceSize, &executor);
    if (ret != 0) {
        LOG_PRINT("aclnnSqrtGetWorkspaceSize failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    // 申请 workspace
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            exitCode = ret;
            goto cleanup;
        }
    }

    // 调用 aclnnSqrt 第二段接口
    ret = aclnnSqrt(workspaceAddr, workspaceSize, executor, stream);
    if (ret != 0) {
        LOG_PRINT("aclnnSqrt failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    // 回读输出 tensor 并与 sqrt(输入) 比较，确保结果错误时用例失败
    ret = aclrtMemcpy(yResult.data(), static_cast<size_t>(elemCount) * sizeof(float), yDeviceAddr,
                      static_cast<size_t>(elemCount) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("copy output back failed. ERROR: %d\n", ret);
        exitCode = ret;
        goto cleanup;
    }

    for (int64_t i = 0; i < elemCount; i++) {
        float expect = std::sqrt(xHostData[i]);
        float diff = std::fabs(yResult[i] - expect);
        float rel = diff / std::max(1.0f, std::fabs(expect));
        if (rel > TOLERANCE) {
            if (mismatch < 5) {
                LOG_PRINT("[ERROR] idx=%lld got=%f expect=%f\n", static_cast<long long>(i), yResult[i], expect);
            }
            mismatch++;
        }
    }
    if (mismatch != 0) {
        LOG_PRINT("[ERROR] aclnn Sqrt result mismatch: %lld/%lld elements\n", static_cast<long long>(mismatch),
                  static_cast<long long>(elemCount));
        exitCode = 1;
    } else {
        LOG_PRINT("[INFO] aclnn Sqrt result verified: %lld elements\n", static_cast<long long>(elemCount));
    }

cleanup:
    if (x != nullptr) {
        aclDestroyTensor(x);
    }
    if (y != nullptr) {
        aclDestroyTensor(y);
    }
    if (xDeviceAddr != nullptr) {
        aclrtFree(xDeviceAddr);
    }
    if (yDeviceAddr != nullptr) {
        aclrtFree(yDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();

    return exitCode;
}
