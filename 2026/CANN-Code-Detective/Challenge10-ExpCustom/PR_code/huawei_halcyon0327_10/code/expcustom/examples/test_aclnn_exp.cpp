#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_exp.h"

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
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return EXIT_FAILURE);
    return 0;
}

struct ExampleBuffers {
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    void* xDevice = nullptr;
    void* yDevice = nullptr;
    void* workspace = nullptr;

    ~ExampleBuffers()
    {
        if (x) aclDestroyTensor(x);
        if (y) aclDestroyTensor(y);
        if (xDevice) aclrtFree(xDevice);
        if (yDevice) aclrtFree(yDevice);
        if (workspace) aclrtFree(workspace);
    }
};

static float ToFloat(float value) { return value; }
static float ToFloat(aclFloat16 value) { return aclFloat16ToFloat(value); }

template <typename T>
static int CheckOutput(const char* dtype, const void* deviceOutput, const std::vector<float>& input,
                       double rtol, double atol)
{
    std::vector<T> output(input.size());
    const size_t bytes = output.size() * sizeof(T);
    auto ret = aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("%s: output readback failed: %d\n", dtype, ret); return ret);

    for (size_t i = 0; i < input.size(); ++i) {
        const double expected = std::exp(static_cast<double>(input[i]));
        const double actual = ToFloat(output[i]);
        const double tolerance = atol + rtol * std::abs(expected);
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
            LOG_PRINT("%s FAIL: y[%zu], x=%.7g, expected=%.9g, actual=%.9g, tolerance=%.3g\n",
                      dtype, i, input[i], expected, actual, tolerance);
            return EXIT_FAILURE;
        }
    }
    LOG_PRINT("%s PASS: checked %zu output elements\n", dtype, output.size());
    return 0;
}

static int RunExample(aclrtStream stream, aclDataType dtype)
{
    ExampleBuffers buffers;
    const std::vector<int64_t> shape = {8, 2048};
    std::vector<float> input(GetShapeSize(shape));
    // These values are exactly representable in both FP16 and FP32.
    constexpr float values[] = {1.0f, 0.0f, -1.0f, 0.5f, -0.5f};
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = values[i % std::size(values)];
    }
    auto ret = CreateAclTensor(input, shape, &buffers.xDevice, dtype, &buffers.x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(std::vector<float>(input.size(), 0), shape, &buffers.yDevice, dtype, &buffers.y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    

    // 调用 aclnnExpGetWorkspaceSize 第一段接口
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnExpGetWorkspaceSize(buffers.x, buffers.y, &workspaceSize, &executor);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnExpGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // 申请 workspace
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&buffers.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用 aclnnExp 第二段接口
    ret = aclnnExp(buffers.workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == 0, LOG_PRINT("aclnnExp failed. ERROR: %d\n", ret); return ret);

    // 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    if (dtype == ACL_FLOAT16) {
        return CheckOutput<aclFloat16>("FP16", buffers.yDevice, input, 2e-3, 2e-6);
    }
    return CheckOutput<float>("FP32", buffers.yDevice, input, 1e-5, 1e-7);
}

int main()
{
    const int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    if (Init(deviceId, &stream) != ACL_SUCCESS) return EXIT_FAILURE;

    const int fp32 = RunExample(stream, ACL_FLOAT);
    const int fp16 = RunExample(stream, ACL_FLOAT16);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return (fp32 == 0 && fp16 == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
