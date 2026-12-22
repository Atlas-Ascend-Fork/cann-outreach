#include "sample_support.h"
#include "aclnn_gelu.h"

namespace {
struct Runtime {
    explicit Runtime(int id) : device(id) {}
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    void start() {
        check(aclInit(nullptr));
        initialized = true;
        check(aclrtSetDevice(device));
        selected = true;
        check(aclrtCreateStream(&stream));
    }
    ~Runtime() {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (selected) {
            aclrtResetDevice(device);
        }
        if (initialized) {
            aclFinalize();
        }
    }
    int device;
    bool initialized = false;
    bool selected = false;
    aclrtStream stream = nullptr;
};
}

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        Runtime runtime(device);
        runtime.start();
        const auto stream = runtime.stream;
        {
            Tensor input_0_0({8, 2048}, ACL_FLOAT, 65536, "x.bin", true, false, root);
            Tensor output_0_0({8, 2048}, ACL_FLOAT, 65536, "y.bin", false, false, root);
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnGeluGetWorkspaceSize(input_0_0.tensor, output_0_0.tensor, &size, &executor));
            auto workspace = allocateDevice(size);
            check(aclnnGelu(workspace.get(), size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
