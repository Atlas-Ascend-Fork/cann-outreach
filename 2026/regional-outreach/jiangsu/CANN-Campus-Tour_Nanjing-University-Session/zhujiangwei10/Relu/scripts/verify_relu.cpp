#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <dlfcn.h>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_relu.h"

namespace {
using Shape = std::array<int64_t, 4>;
using DeviceBuffer = std::unique_ptr<void, decltype(&aclrtFree)>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using GetWorkspaceSize = decltype(&aclnnReluGetWorkspaceSize);
using RunRelu = decltype(&aclnnRelu);

void Check(int64_t status, const char* operation)
{
    if (status != 0) {
        throw std::runtime_error(std::string(operation) + " failed with status " + std::to_string(status));
    }
}

struct AclSession {
    ~AclSession()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (device >= 0) {
            aclrtResetDevice(device);
        }
        if (initialized) {
            aclnnFinalize();
        }
    }

    bool initialized = false;
    int32_t device = -1;
    aclrtStream stream = nullptr;
};

template <typename Function>
Function LoadSymbol(void* library, const char* name)
{
    dlerror();
    auto* symbol = dlsym(library, name);
    const char* error = dlerror();
    if (error != nullptr || symbol == nullptr) {
        const std::string detail = error == nullptr ? "" : std::string(" ( ") + error + " )";
        throw std::runtime_error(std::string("Unable to load ") + name + detail);
    }
    return reinterpret_cast<Function>(symbol);
}

DeviceBuffer Allocate(std::size_t bytes)
{
    void* address = nullptr;
    if (bytes > 0) {
        Check(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc");
    }
    return DeviceBuffer(address, aclrtFree);
}

Tensor MakeTensor(const Shape& shape, const Shape& strides, void* address)
{
    Tensor result(aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0,
        ACL_FORMAT_ND, shape.data(), shape.size(), address), aclDestroyTensor);
    if (!result) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return result;
}

void Verify(const Shape& shape, aclrtStream stream, GetWorkspaceSize getWorkspaceSize, RunRelu runRelu)
{
    Shape strides{};
    std::size_t count = 1;
    int64_t stride = 1;
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
        const auto dim = shape[axis - 1];
        strides[axis - 1] = stride;
        stride *= std::max<int64_t>(dim, 1);
        count *= static_cast<std::size_t>(dim);
    }

    constexpr std::size_t kGuardElements = 16;
    constexpr uint16_t kSentinel = 0xffff;
    constexpr uint16_t kSign = 0x8000;
    std::vector<uint16_t> input(count);
    std::vector<uint16_t> output(count + kGuardElements, kSentinel);
    for (std::size_t i = 0; i < count; ++i) {
        const auto magnitude = static_cast<uint16_t>(0x0400 + (i * 13 + i / 11) % 0x7800);
        input[i] = i % 2 == 0 ? static_cast<uint16_t>(magnitude | kSign) : magnitude;
        if (i % 7 == 2) {
            input[i] = 0;
        }
    }

    const std::size_t inputBytes = input.size() * sizeof(uint16_t);
    const std::size_t outputBytes = output.size() * sizeof(uint16_t);
    const auto xDevice = Allocate(std::max(inputBytes, sizeof(uint16_t)));
    const auto yDevice = Allocate(outputBytes);
    if (inputBytes > 0) {
        Check(aclrtMemcpy(xDevice.get(), inputBytes, input.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "copy input to device");
    }
    Check(aclrtMemcpy(yDevice.get(), outputBytes, output.data(), outputBytes, ACL_MEMCPY_HOST_TO_DEVICE),
        "initialize output on device");

    const auto x = MakeTensor(shape, strides, xDevice.get());
    const auto y = MakeTensor(shape, strides, yDevice.get());
    uint64_t workspaceBytes = 0;
    aclOpExecutor* executor = nullptr;
    Check(getWorkspaceSize(x.get(), y.get(), &workspaceBytes, &executor), "aclnnReluGetWorkspaceSize");
    const auto workspace = Allocate(workspaceBytes);
    Check(runRelu(workspace.get(), workspaceBytes, executor, stream), "aclnnRelu");
    Check(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    Check(aclrtMemcpy(output.data(), outputBytes, yDevice.get(), outputBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "copy output to host");

    for (std::size_t i = 0; i < count; ++i) {
        const uint16_t expected = (input[i] & kSign) != 0 ? 0 : input[i];
        if (output[i] != expected) {
            throw std::runtime_error("Incorrect FP16 result at element " + std::to_string(i));
        }
    }
    for (std::size_t i = count; i < output.size(); ++i) {
        if (output[i] != kSentinel) {
            throw std::runtime_error("Output write beyond the tensor at element " + std::to_string(i));
        }
    }

    std::cout << "PASS [" << shape[0] << ", " << shape[1] << ", " << shape[2] << ", " << shape[3] << "]\n";
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "Usage: verify_relu <custom_opapi_library> <device_id>\n";
        return 2;
    }

    try {
        const std::string deviceArgument = argv[2];
        std::size_t parsed = 0;
        const long device = std::stol(deviceArgument, &parsed);
        if (parsed != deviceArgument.size() || device < 0 || device > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("Device ID must be a non-negative int32");
        }

        // Resolve both entry points from this project's OPP library by absolute path.
        const auto closeLibrary = [](void* handle) { dlclose(handle); };
        std::unique_ptr<void, decltype(closeLibrary)> library(dlopen(argv[1], RTLD_NOW | RTLD_LOCAL), closeLibrary);
        if (!library) {
            throw std::runtime_error(dlerror());
        }
        const auto getWorkspaceSize = LoadSymbol<GetWorkspaceSize>(library.get(), "aclnnReluGetWorkspaceSize");
        const auto runRelu = LoadSymbol<RunRelu>(library.get(), "aclnnRelu");

        AclSession session;
        Check(aclnnInit(nullptr), "aclnnInit");
        session.initialized = true;
        Check(aclrtSetDevice(static_cast<int32_t>(device)), "aclrtSetDevice");
        session.device = static_cast<int32_t>(device);
        Check(aclrtCreateStream(&session.stream), "aclrtCreateStream");

        const Shape cases[] = {
            {1, 1, 0, 9}, {1, 1, 1, 1}, {2, 1, 3, 5}, {1, 2, 2, 8}, {1, 1, 1, 4097}, {2, 3, 7, 4097},
        };
        for (const auto& shape : cases) {
            Verify(shape, session.stream, getWorkspaceSize, runRelu);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    return 0;
}
