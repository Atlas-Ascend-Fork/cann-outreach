#include "acl/acl.h"
#include "aclnn_leaky_relu_custom.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int64_t shape[] = {8, 200, 1024};
constexpr int64_t strides[] = {200 * 1024, 1024, 1};
constexpr size_t count = shape[0] * shape[1] * shape[2];
constexpr size_t bytes = count * sizeof(float);

void Check(int code, const char *call)
{
    if (code == 0) return;
    const char *detail = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(call) + " failed: " + std::to_string(code) +
                             (detail ? std::string("\n") + detail : ""));
}
#define CHECK(call) Check((call), #call)

struct Resources {
    bool initialized = false, deviceSet = false;
    aclrtStream stream = nullptr;
    void *x = nullptr, *y = nullptr, *workspace = nullptr;
    aclTensor *input = nullptr, *output = nullptr;
    ~Resources()
    {
        if (stream) aclrtSynchronizeStream(stream);
        if (output) aclDestroyTensor(output);
        if (input) aclDestroyTensor(input);
        if (workspace) aclrtFree(workspace);
        if (y) aclrtFree(y);
        if (x) aclrtFree(x);
        if (stream) aclrtDestroyStream(stream);
        if (deviceSet) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

aclTensor *MakeTensor(void *data)
{
    auto *tensor = aclCreateTensor(shape, 3, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, shape, 3, data);
    if (!tensor) throw std::runtime_error("aclCreateTensor failed");
    return tensor;
}

int Run()
{
    constexpr float a = 0.1f;
    std::vector<float> x(count), y(count);
    // 固定输入覆盖正数、负数和零，各核的数据起点不同。
    for (size_t i = 0; i < count; ++i) {
        x[i] = (static_cast<int>((i * 97) % 20011) - 10005) / 512.0f;
    }
    x[0] = -10.0f;
    x[1] = -1.0f;
    x[2] = 0.0f;
    x[3] = 2.0f;

    Resources r;
    CHECK(aclInit(nullptr));
    r.initialized = true;
    CHECK(aclrtSetDevice(0));
    r.deviceSet = true;
    CHECK(aclrtCreateStream(&r.stream));
    CHECK(aclrtMalloc(&r.x, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&r.y, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(r.x, bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemset(r.y, bytes, 0xff, bytes));
    r.input = MakeTensor(r.x);
    r.output = MakeTensor(r.y);

    // FrameworkLaunch 先获取执行器和工作空间大小，再下发自定义算子。
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CHECK(aclnnLeakyReluCustomGetWorkspaceSize(r.input, a, r.output, &workspaceSize, &executor));
    if (workspaceSize) {
        CHECK(aclrtMalloc(&r.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK(aclnnLeakyReluCustom(r.workspace, workspaceSize, executor, r.stream));
    CHECK(aclrtSynchronizeStream(r.stream));
    CHECK(aclrtMemcpy(y.data(), bytes, r.y, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    size_t errors = 0;
    float maxError = 0;
    for (size_t i = 0; i < count; ++i) {
        const float expected = x[i] < 0 ? a * x[i] : x[i];
        const float diff = std::abs(y[i] - expected);
        const bool bad = !std::isfinite(y[i]) || diff > 1e-6f + 1e-5f * std::abs(expected);
        if (i < 4 || (bad && errors < 5)) {
            std::cout << "i=" << i << " x=" << x[i] << " y=" << y[i]
                      << " expected=" << expected << '\n';
        }
        if (bad) ++errors;
        if (std::isfinite(diff)) maxError = std::max(maxError, diff);
    }
    std::cout << "a=" << a << " max_finite_abs_error=" << maxError << '\n';
    std::cout << (errors ? "[FAIL] " : "[PASS] ") << "LeakyReluCustom "
              << count - errors << '/' << count << '\n';
    return errors ? 1 : 0;
}
} // namespace

int main()
{
    try {
        return Run();
    } catch (const std::exception &e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        return 1;
    }
}
