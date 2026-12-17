#include "sample_support.h"
#include "aclnn_addcmul.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        const std::string dtype = argc > 3 ? argv[3] : "float32";
        if (dtype != "float16" && dtype != "float32")
            throw std::runtime_error("expected float16 or float32");
        const bool isHalf = dtype == "float16";
        const auto aclType = isHalf ? ACL_FLOAT16 : ACL_FLOAT;
        const double value = argc > 4 ? std::stod(argv[4]) : 0.5;
        const int64_t rows = argc > 5 ? std::stoi(argv[5]) : 8;
        const int64_t cols = argc > 6 ? std::stoi(argv[6]) : 2048;
        if (rows <= 0 || cols <= 0)
            throw std::runtime_error("expected positive shape dimensions");
        const std::vector<int64_t> shape{rows, cols};
        const size_t bytes = static_cast<size_t>(rows * cols) * (isHalf ? 2 : 4);
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input(shape, aclType, bytes, "input.bin", true, false, root);
            Tensor x1(shape, aclType, bytes, "x1.bin", true, false, root);
            Tensor x2(shape, aclType, bytes, "x2.bin", true, false, root);
            Tensor output(shape, aclType, bytes, "y.bin", false, false, root);
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnAddcmulGetWorkspaceSize(
                input.tensor,
                x1.tensor,
                x2.tensor,
                value,
                output.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnAddcmul(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
