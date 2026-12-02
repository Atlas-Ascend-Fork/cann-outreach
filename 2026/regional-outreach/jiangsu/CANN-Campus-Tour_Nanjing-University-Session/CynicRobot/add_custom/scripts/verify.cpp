#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_add_custom.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Shape = std::array<int64_t, 2>;
using DeviceBuffer = std::unique_ptr<void, decltype(&aclrtFree)>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(status) + ")");
    }
}

DeviceBuffer Allocate(size_t bytes)
{
    void* address = nullptr;
    if (bytes != 0) {
        Check(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    return DeviceBuffer(address, aclrtFree);
}

Tensor MakeTensor(const Shape& shape, void* address)
{
    Tensor tensor(aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), address), aclDestroyTensor);
    if (!tensor) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return tensor;
}

void Verify(const Shape& shape, aclrtStream stream)
{
    const size_t count = static_cast<size_t>(shape[0] * shape[1]);
    const size_t bytes = count * sizeof(aclFloat16);
    std::vector<aclFloat16> x(count), y(count), z(count, aclFloatToFloat16(2048.0F));
    for (size_t i = 0; i < count; ++i) {
        x[i] = aclFloatToFloat16(static_cast<float>(static_cast<int>(i % 101) - 50) / 8.0F);
        y[i] = aclFloatToFloat16(static_cast<float>(static_cast<int>(i % 23) - 11) / 16.0F);
    }

    auto xDevice = Allocate(bytes);
    auto yDevice = Allocate(bytes);
    auto zDevice = Allocate(bytes);
    Check(aclrtMemcpy(xDevice.get(), bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy x to NPU");
    Check(aclrtMemcpy(yDevice.get(), bytes, y.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy y to NPU");
    Check(aclrtMemcpy(zDevice.get(), bytes, z.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "initialize z on NPU");

    const auto xTensor = MakeTensor(shape, xDevice.get());
    const auto yTensor = MakeTensor(shape, yDevice.get());
    const auto zTensor = MakeTensor(shape, zDevice.get());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    Check(aclnnAddCustomGetWorkspaceSize(xTensor.get(), yTensor.get(), zTensor.get(), &workspaceSize, &executor),
          "aclnnAddCustomGetWorkspaceSize");
    auto workspace = Allocate(workspaceSize);
    Check(aclnnAddCustom(workspace.get(), workspaceSize, executor, stream), "aclnnAddCustom");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    Check(aclrtMemcpy(z.data(), bytes, zDevice.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy z to host");

    for (size_t i = 0; i < count; ++i) {
        const auto expectedHalf = aclFloatToFloat16(aclFloat16ToFloat(x[i]) + aclFloat16ToFloat(y[i]));
        if (aclFloat16ToFloat(z[i]) != aclFloat16ToFloat(expectedHalf)) {
            throw std::runtime_error("Wrong result at element " + std::to_string(i) + " for shape [" +
                                     std::to_string(shape[0]) + ", " + std::to_string(shape[1]) + "]");
        }
    }
    std::cout << "PASS [" << shape[0] << ", " << shape[1] << "]\n";
}

}  // namespace

int main()
{
    constexpr int kDevice = 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSet = false;
    int result = 0;
    try {
        Check(aclInit(nullptr), "aclInit");
        initialized = true;
        Check(aclrtSetDevice(kDevice), "aclrtSetDevice");
        deviceSet = true;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");

        const std::array<Shape, 5> shapes{{{1, 1}, {3, 17}, {2, 16}, {1, 4097}, {9, 4097}}};
        for (const auto& shape : shapes) {
            Verify(shape, stream);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }

    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    if (deviceSet) {
        aclrtResetDevice(kDevice);
    }
    if (initialized) {
        aclFinalize();
    }
    return result;
}
