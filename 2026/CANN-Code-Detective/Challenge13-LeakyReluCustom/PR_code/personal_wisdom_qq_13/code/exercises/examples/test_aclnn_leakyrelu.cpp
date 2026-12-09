#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_leakyrelu.h"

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

int64_t NumElemsOf(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int SetupAcl(int32_t deviceId, aclrtStream* stream)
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
int MakeAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto elemCount = NumElemsOf(shape);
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
    auto ret = SetupAcl(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("acl setup failed. ERROR: %d\n", ret); return ret);

    /* 用例：(2048, 8) float32，(i%16-8)*0.25 正负兼有，斜率 0.2 */
    std::vector<int64_t> shape = {2048, 8};
    const size_t count = 2048 * 8;
    const float alpha = 0.2f;
    std::vector<float> hostIn(count);
    for (size_t i = 0; i < count; i++) {
        hostIn[i] = static_cast<float>(static_cast<int>(i % 16) - 8) * 0.25f;
    }

    aclTensor* xTensor = nullptr;
    void* xAddr = nullptr;
    ret = MakeAclTensor(hostIn, shape, &xAddr, aclDataType::ACL_FLOAT, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* yTensor = nullptr;
    void* yAddr = nullptr;
    std::vector<float> hostOut(count, 0.0f);
    ret = MakeAclTensor(hostOut, shape, &yAddr, aclDataType::ACL_FLOAT, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    /* 两段式调用：属性 negative_slope 位于输入之后、输出之前 */
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnLeakyreluGetWorkspaceSize(xTensor, alpha, yTensor, &wsSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnLeakyreluGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* wsAddr = nullptr;
    if (wsSize > 0) {
        ret = aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("alloc workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnLeakyrelu(wsAddr, wsSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnLeakyrelu failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("sync failed. ERROR: %d\n", ret); return ret);

    /* 回读核对：分段函数逐元素比对 */
    std::vector<float> got(count, 0.0f);
    ret = aclrtMemcpy(got.data(), got.size() * sizeof(float), yAddr, got.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("readback failed. ERROR: %d\n", ret); return ret);
    size_t wrong = 0;
    for (size_t i = 0; i < count; i++) {
        float ref = hostIn[i] >= 0.0f ? hostIn[i] : alpha * hostIn[i];
        if (std::fabs(got[i] - ref) > 1e-4f * std::fmax(1.0f, std::fabs(ref))) {
            if (wrong < 5) {
                LOG_PRINT("diff at %zu: got %f, want %f\n", i, got[i], ref);
            }
            wrong++;
        }
    }
    CHECK_RET(wrong == 0, LOG_PRINT("verify failed: %zu elements\n", wrong); return 1);

    LOG_PRINT("leakyrelu example passed\n");

    aclDestroyTensor(xTensor);
    aclrtFree(xAddr);
    aclDestroyTensor(yTensor);
    aclrtFree(yAddr);
    if (wsSize > 0) {
        aclrtFree(wsAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
