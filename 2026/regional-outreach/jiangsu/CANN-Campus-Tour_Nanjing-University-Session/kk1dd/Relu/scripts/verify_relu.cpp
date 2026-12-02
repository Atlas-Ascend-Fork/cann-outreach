#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_relu.h"

namespace {

void Check(int status, const char* operation)
{
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed with status %d\n", operation, status);
        std::exit(EXIT_FAILURE);
    }
}

template <typename Function>
Function Load(void* library, const char* name)
{
    auto* symbol = dlsym(library, name);
    if (symbol == nullptr) {
        std::fprintf(stderr, "%s: %s\n", name, dlerror());
        std::exit(EXIT_FAILURE);
    }
    return reinterpret_cast<Function>(symbol);
}

using WorkspaceFn = decltype(&aclnnReluGetWorkspaceSize);
using RunFn = decltype(&aclnnRelu);
using Shape = std::array<int64_t, 4>;

bool Verify(const Shape& shape, aclrtStream stream, WorkspaceFn getWorkspace, RunFn run)
{
    Shape strides{1, 1, 1, 1};
    for (size_t axis = shape.size() - 1; axis > 0; --axis) {
        strides[axis - 1] = strides[axis] * shape[axis];
    }
    const size_t count = static_cast<size_t>(shape[0] * strides[0]);
    const size_t bytes = count * sizeof(aclFloat16);
    std::vector<aclFloat16> input(count);
    std::vector<aclFloat16> output(count);
    for (size_t i = 0; i < count; ++i) {
        input[i] = aclFloatToFloat16(static_cast<float>(static_cast<int>(i % 17) - 8));
    }

    void* deviceInput = nullptr;
    void* deviceOutput = nullptr;
    Check(aclrtMalloc(&deviceInput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate input");
    Check(aclrtMalloc(&deviceOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate output");
    Check(aclrtMemcpy(deviceInput, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "copy input");

    auto* x = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(),
                              0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceInput);
    auto* y = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(),
                              0, ACL_FORMAT_ND, shape.data(), shape.size(), deviceOutput);
    if (x == nullptr || y == nullptr) {
        std::fprintf(stderr, "aclCreateTensor failed\n");
        std::exit(EXIT_FAILURE);
    }

    uint64_t workspaceBytes = 0;
    aclOpExecutor* executor = nullptr;
    Check(getWorkspace(x, y, &workspaceBytes, &executor), "get workspace");
    void* workspace = nullptr;
    if (workspaceBytes != 0) {
        Check(aclrtMalloc(&workspace, workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST),
              "allocate workspace");
    }
    Check(run(workspace, workspaceBytes, executor, stream), "run custom Relu");
    Check(aclrtSynchronizeStream(stream), "synchronize stream");
    Check(aclrtMemcpy(output.data(), bytes, deviceOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST),
          "copy output");

    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyAclOpExecutor(executor);
    if (workspace != nullptr) {
        Check(aclrtFree(workspace), "free workspace");
    }
    Check(aclrtFree(deviceInput), "free input");
    Check(aclrtFree(deviceOutput), "free output");

    for (size_t i = 0; i < count; ++i) {
        const float expected = std::max(aclFloat16ToFloat(input[i]), 0.0f);
        const float actual = aclFloat16ToFloat(output[i]);
        if (actual != expected) {
            std::fprintf(stderr, "%zu elements, index %zu: expected %g, got %g\n",
                         count, i, expected, actual);
            return false;
        }
    }
    std::printf("PASS: %zu elements\n", count);
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s /path/to/libcust_opapi.so\n", argv[0]);
        return EXIT_FAILURE;
    }
    // Resolve the generated API from this package even if CANN provides a namesake.
    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        std::fprintf(stderr, "%s\n", dlerror());
        return EXIT_FAILURE;
    }
    const auto getWorkspace = Load<WorkspaceFn>(library, "aclnnReluGetWorkspaceSize");
    const auto run = Load<RunFn>(library, "aclnnRelu");
    Check(aclnnInit(nullptr), "aclnnInit");
    Check(aclrtSetDevice(0), "set device");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "create stream");

    const bool passed = Verify({1, 1, 1, 1}, stream, getWorkspace, run)
        && Verify({1, 1, 16, 128}, stream, getWorkspace, run)
        && Verify({1, 2, 17, 123}, stream, getWorkspace, run);

    Check(aclrtDestroyStream(stream), "destroy stream");
    Check(aclrtResetDevice(0), "reset device");
    aclnnFinalize();
    dlclose(library);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
