#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_addcmul.h"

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 构造三个输入 tensor（正负相间的数据）
    aclTensor* input = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    void* inputDeviceAddr = nullptr;
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    std::vector<int64_t> shape = {8, 2048};
    std::vector<float> inputHostData(16384, 1);
    std::vector<float> x1HostData(16384, 1);
    std::vector<float> x2HostData(16384, 1);
    for (int64_t i = 0; i < 16384; i++) {
        inputHostData[i] = static_cast<float>((i % 16) - 8) * 0.25f;
        x1HostData[i] = static_cast<float>((i % 8) - 4) * 0.5f;
        x2HostData[i] = static_cast<float>((i % 4) - 2);
    }
    ret = CreateAclTensor(inputHostData, shape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(x1HostData, shape, &x1DeviceAddr, aclDataType::ACL_FLOAT, &x1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(x2HostData, shape, &x2DeviceAddr, aclDataType::ACL_FLOAT, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输出 tensor
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    std::vector<float> yHostData(16384, 0);
    ret = CreateAclTensor(yHostData, shape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 属性：乘积缩放系数 value（按 aclnn 契约以 aclScalar* 传入，而不是裸 float）
    const float valueHost = 0.5f;
    aclScalar* valueScalar = aclCreateScalar(&valueHost, aclDataType::ACL_FLOAT);
    CHECK_RET(valueScalar != nullptr, LOG_PRINT("aclCreateScalar failed\n"); return -1);

    // 调用 aclnnAddcmulGetWorkspaceSize 第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnAddcmulGetWorkspaceSize(input, x1, x2, valueScalar, y, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnAddcmulGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnAddcmul 第二段接口
    ret = aclnnAddcmul(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnAddcmul failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 回拷输出并与期望值逐元素比对，避免任何计算错误被静默放过
    const int64_t elemCount = GetShapeSize(shape);
    std::vector<float> yResult(static_cast<size_t>(elemCount), 0.0f);
    const size_t byteSize = static_cast<size_t>(elemCount) * sizeof(float);
    ret = aclrtMemcpy(yResult.data(), byteSize, yDeviceAddr, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result back failed. ERROR: %d\n", ret); return ret);

    int64_t firstBadIdx = -1;
    float firstBadGot = 0.0f;
    float firstBadExpect = 0.0f;
    float maxAbsDiff = 0.0f;
    const float rtol = 3e-3f;
    const float atol = 3e-3f;
    for (int64_t i = 0; i < elemCount; i++) {
        const float expect = inputHostData[i] + valueHost * x1HostData[i] * x2HostData[i];
        const float diff = std::fabs(yResult[i] - expect);
        if (diff > maxAbsDiff) {
            maxAbsDiff = diff;
        }
        const float tol = atol + rtol * std::fabs(expect);
        if (diff > tol && firstBadIdx < 0) {
            firstBadIdx = i;
            firstBadGot = yResult[i];
            firstBadExpect = expect;
        }
    }

    LOG_PRINT("addcmul verify: max abs diff = %f\n", maxAbsDiff);
    if (firstBadIdx >= 0) {
        LOG_PRINT("addcmul verify FAILED at idx = %ld, got = %f, expect = %f\n",
                  static_cast<long>(firstBadIdx), firstBadGot, firstBadExpect);
        aclDestroyScalar(valueScalar);
        return -1;
    }
    LOG_PRINT("addcmul verify PASSED: %ld elements, value = %f\n", static_cast<long>(elemCount), valueHost);

    // 释放资源
    aclDestroyScalar(valueScalar);
    aclDestroyTensor(input);
    aclrtFree(inputDeviceAddr);
    aclDestroyTensor(x1);
    aclrtFree(x1DeviceAddr);
    aclDestroyTensor(x2);
    aclrtFree(x2DeviceAddr);

    aclDestroyTensor(y);
    aclrtFree(yDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
