#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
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

// 构造 float16 aclTensor（host 侧用 float 存储输入值，内部转换为 half）
int CreateAclTensor(
    const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclTensor** tensor)
{
    auto elemCount = GetShapeSize(shape);
    auto size = elemCount * 2; // float16 元素大小 2 字节
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<uint8_t> convBuf(size);
    for (int64_t i = 0; i < elemCount; i++) {
        uint16_t h = FloatToHalf(hostData[i]);
        memcpy(convBuf.data() + i * 2, &h, 2);
    }
    ret = aclrtMemcpy(*deviceAddr, size, convBuf.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2 维 shape [N2, N1]
    std::vector<int64_t> shape = {8, 2048};
    int64_t elemCount = GetShapeSize(shape);

    // 构造输入 tensor x
    aclTensor* x = nullptr;
    void* xDeviceAddr = nullptr;
    std::vector<float> xHostData(elemCount, 1.0f);
    ret = CreateAclTensor(xHostData, shape, &xDeviceAddr, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输入 tensor y
    aclTensor* y = nullptr;
    void* yDeviceAddr = nullptr;
    std::vector<float> yHostData(elemCount, 1.0f);
    ret = CreateAclTensor(yHostData, shape, &yDeviceAddr, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 构造输出 tensor z
    aclTensor* z = nullptr;
    void* zDeviceAddr = nullptr;
    std::vector<float> zHostData(elemCount, 0.0f);
    ret = CreateAclTensor(zHostData, shape, &zDeviceAddr, &z);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 调用 aclnnAddCustomGetWorkspaceSize 第一段接口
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

    // 调用 aclnnAddCustom 第二段接口
    ret = aclnnAddCustom(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnAddCustom failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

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

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("add_custom example run success.\n");
    return 0;
}
