#include "sample_support.h"
#include "aclnn_leakyrelu.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        std::string dtype = argc > 3 ? argv[3] : "float32";
        if (dtype != "float32" && dtype != "float16")
            throw std::invalid_argument("dtype must be float32 or float16");
        aclDataType type = dtype == "float16" ? ACL_FLOAT16 : ACL_FLOAT;
        size_t bytes = 16384 * (dtype == "float16" ? 2 : 4);
        double slope = argc > 4 ? std::stod(argv[4]) : 0.01;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({8, 2048}, type, bytes, "x.bin", true, false, root);
            Tensor output_0_0({8, 2048}, type, bytes, "y.bin", false, false, root);
            double attr_0 = slope;
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnLeakyreluGetWorkspaceSize(
                input_0_0.tensor,
                attr_0,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnLeakyrelu(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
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
