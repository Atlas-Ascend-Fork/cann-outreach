#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnn_add_custom.h"

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    throw std::runtime_error(#call " failed: " + std::to_string(rc)); \
} } while (0)

struct Buffer {
    void *ptr = nullptr;
    aclTensor *tensor = nullptr;
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer()
    {
        if (tensor) aclDestroyTensor(tensor);
        if (ptr) aclrtFree(ptr);
    }
    void Init(int64_t rows, int64_t cols, const std::vector<aclFloat16> &data)
    {
        const size_t bytes = data.size() * sizeof(aclFloat16);
        CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMemcpy(ptr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        int64_t dims[] = {rows, cols}, strides[] = {cols, 1};
        tensor = aclCreateTensor(dims, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 2, ptr);
        if (!tensor) throw std::runtime_error("aclCreateTensor failed");
    }
};

static void Verify(aclrtStream stream, int64_t rows, int64_t cols)
{
    const size_t n = rows * cols;
    std::vector<aclFloat16> x(n), y(n), z(n, aclFloatToFloat16(-128.0f));
    // All test values and their sums are exactly representable as half.
    for (size_t i = 0; i < n; ++i) {
        x[i] = aclFloatToFloat16((static_cast<int>(i % 101) - 50) / 8.0f);
        y[i] = aclFloatToFloat16((static_cast<int>((i * 17) % 53) - 26) / 4.0f);
    }
    Buffer dx, dy, dz, workspace;
    dx.Init(rows, cols, x);
    dy.Init(rows, cols, y);
    dz.Init(rows, cols, z);
    aclOpExecutor *executor = nullptr;
    uint64_t size = 0;
    CHECK(aclnnAddCustomGetWorkspaceSize(dx.tensor, dy.tensor, dz.tensor, &size, &executor));
    if (size) CHECK(aclrtMalloc(&workspace.ptr, size, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclnnAddCustom(workspace.ptr, size, executor, stream));
    CHECK(aclrtSynchronizeStream(stream));
    const size_t bytes = n * sizeof(aclFloat16);
    CHECK(aclrtMemcpy(z.data(), bytes, dz.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < n; ++i) {
        float ref = aclFloat16ToFloat(x[i]) + aclFloat16ToFloat(y[i]);
        if (aclFloat16ToFloat(z[i]) != ref) {
            throw std::runtime_error("Mismatch at [" + std::to_string(i / cols) + "," +
                                     std::to_string(i % cols) + "]");
        }
    }
    std::cout << rows << " x " << cols << " PASS\n";
}

int main()
{
    aclrtStream stream = nullptr;
    bool initialized = false, device = false;
    int status = 0;
    try {
        CHECK(aclInit(nullptr));
        initialized = true;
        CHECK(aclrtSetDevice(0);
        device = true;
        CHECK(aclrtCreateStream(&stream));
        Verify(stream, 1, 1);
        Verify(stream, 3, 17);
        Verify(stream, 64, 64);
        Verify(stream, 1, 4097);
        Verify(stream, 513, 1025);
    } catch (const std::exception &err) {
        std::cerr << err.what() << '\n';
        status = 1;
    }
    if (stream) aclrtDestroyStream(stream);
    if (device) aclrtResetDevice(0);
    if (initialized) aclFinalize();
    return status;
}