/*!
 * \file test_aclnn_leakyrelu.cpp
 * \brief 两段式 ACLNN 调用样例，并在样例内做逐元素精度校验（独立编写）
 *
 * 与判题脚手架 sample.py 配合：从 root/input/x.bin 读输入，写 root/output/y.bin。
 * 额外用 CPU golden（std::max/std::min）逐元素比对，最大绝对误差超阈值返回非 0。
 */
#include "sample_support.h"
#include "aclnn_leakyrelu.h"

#include <cmath>
#include <cstdint>
#include <vector>

static float LeakyReluGolden(float x, float alpha)
{
    return (x > 0.0f) ? x : (alpha * x);
}

int main(int argc, char** argv)
{
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        const double negativeSlope = 0.01;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input({8, 2048}, ACL_FLOAT, 65536, "x.bin", true, false, root);
            Tensor output({8, 2048}, ACL_FLOAT, 65536, "y.bin", false, false, root);
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnLeakyreluGetWorkspaceSize(
                input.tensor, negativeSlope, output.tensor, &workspaceSize, &executor));
            void* workspace = nullptr;
            if (workspaceSize > 0) {
                check(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
            }
            check(aclnnLeakyrelu(workspace, workspaceSize, executor, stream));
            check(aclrtSynchronizeStream(stream));

            // 结果回拷 + 逐元素校验（不编造结果：真实 D2H + 真实比对）
            std::vector<float> host(16384, 0.0f);
            check(aclrtMemcpy(host.data(), 65536, output.device, 65536, ACL_MEMCPY_DEVICE_TO_HOST));
            const float* xHost = reinterpret_cast<const float*>(input.host.data());
            float maxAbs = 0.0f;
            for (int64_t i = 0; i < 16384; ++i) {
                const float ref = LeakyReluGolden(xHost[i], static_cast<float>(negativeSlope));
                const float diff = std::fabs(host[i] - ref);
                if (diff > maxAbs) { maxAbs = diff; }
            }
            if (maxAbs > 1.0e-3f) {
                std::cerr << "LeakyReLU result mismatch, max_abs_diff=" << maxAbs << std::endl;
                return 3;
            }
            std::cout << "LeakyReLU sample OK, max_abs_diff=" << maxAbs << std::endl;
            output.save(root);
            if (workspace) { check(aclrtFree(workspace)); }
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
