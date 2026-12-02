#include "sample_support.h"
#include "aclnn_clip_by_value.h"
#include <cmath>
#include <cstring>

// Match samples/sample.py: float64 comparison, equal_nan, rtol/atol/tol=1e-4.
static void VerifyOutput(const Tensor& output, const std::string& root)
{
    const auto golden = read_file(root + "/golden/" + output.file, output.bytes);
    if (output.bytes % sizeof(float) != 0 || output.host.size() != output.bytes)
        throw std::runtime_error("invalid float32 output size");
    const size_t count = output.bytes / sizeof(float);
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        float actual, expected;
        std::memcpy(&actual, output.host.data() + i * sizeof(float), sizeof(float));
        std::memcpy(&expected, golden.data() + i * sizeof(float), sizeof(float));
        const double a = actual, b = expected;
        const bool close = a == b || (std::isnan(a) && std::isnan(b)) ||
            (std::isfinite(a) && std::isfinite(b) &&
             std::abs(a - b) <= 1e-4 + 1e-4 * std::abs(b));
        if (!close)
            ++bad;
    }
    if (bad > 1e-4 * count)
        throw std::runtime_error("Wrong Answer: " + output.file + ", mismatched=" +
                                 std::to_string(bad) + "/" + std::to_string(count));
    std::cout << "PASS: " << output.file << ", mismatched=" << bad << "/" << count << std::endl;
}

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({8, 2048}, ACL_FLOAT, 65536, "x.bin", true, false, root);
            Tensor input_1_0({8, 2048}, ACL_FLOAT, 65536, "clip_value_min.bin", true, false, root);
            Tensor input_2_0({8, 2048}, ACL_FLOAT, 65536, "clip_value_max.bin", true, false, root);
            Tensor output_0_0({8, 2048}, ACL_FLOAT, 65536, "y.bin", false, false, root);
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnClipByValueGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                input_2_0.tensor,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnClipByValue(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
            VerifyOutput(output_0_0, root);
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
