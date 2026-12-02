/**
 * aclnn-based functional verification for the add_custom operator.
 *
 * Loads x / y / z_ref from a .npz file (produced by scripts/generate_test_data.py),
 * runs the installed aclnnAddCustom operator on the device, then compares the
 * output z against the reference z = x + y element by element.
 *
 * Build (requires the CANN environment AND the installed operator package env):
 *   cmake -S . -B build && cmake --build build
 * Run:
 *   ./build/verify_add_custom data/add_custom_test_4_2048.npz [deviceId]
 *
 * NOTE: the aclnn interface name / signature follows the CANN 8.x generator.
 * If your CANN version generated aclnn_add_custom.h with a different signature
 * (e.g. shape pointer parameters), adjust the two aclnnAddCustom* calls below
 * to match that header.
 */
#include <acl/acl.h>
#include <aclnn/aclnn_add_custom.h>

#include <cstdlib>
#include <string>
#include <vector>

#include "npy.hpp"

#define CHECK_ACL(call)                                                          \
    do {                                                                         \
        const aclRet_t ret_ = (call);                                            \
        if (ret_ != ACL_SUCCESS) {                                               \
            std::fprintf(stderr, "[ACL] %s failed: %d\n", #call, (int)ret_);     \
            return 1;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_ACLNN(call)                                                        \
    do {                                                                         \
        const aclnnStatus_t ret_ = (call);                                       \
        if (ret_ != ACLNN_SUCCESS) {                                             \
            std::fprintf(stderr, "[aclnn] %s failed: %d\n", #call, (int)ret_);   \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main(int argc, char **argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <test.npz> [deviceId]\n", argv[0]);
        return 2;
    }
    const std::string npzPath = argv[1];
    const int deviceId = (argc >= 3) ? std::atoi(argv[2]) : 0;

    // ---- 1. Load host data ----------------------------------------------------
    const std::vector<float> x = npy::loadNpzAsFloat(npzPath, "x");
    const std::vector<float> y = npy::loadNpzAsFloat(npzPath, "y");
    const std::vector<float> zRef = npy::loadNpzAsFloat(npzPath, "z_ref");
    const size_t totalLength = x.size();
    std::printf("[verify] loaded %zu elements from %s\n", totalLength, npzPath.c_str());

    std::vector<float> zOut(totalLength);

    // ---- 2. acl / aclrt context ------------------------------------------------
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    // ---- 3. Device buffers -----------------------------------------------------
    void *xDev = nullptr;
    void *yDev = nullptr;
    void *zDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, totalLength * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, totalLength * sizeof(float), x.data(),
                          totalLength * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&yDev, totalLength * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(yDev, totalLength * sizeof(float), y.data(),
                          totalLength * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMalloc(&zDev, totalLength * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

    // ---- 4. Run aclnnAddCustom -------------------------------------------------
    void *workspace = nullptr;
    size_t workspaceSize = 0;
    aclnnAddCustom opInfo;
    CHECK_ACLNN(aclnnAddCustomGetWorkspace(workspace, workspaceSize, xDev, yDev, zDev,
                                           totalLength, &opInfo));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    CHECK_ACLNN(aclnnAddCustom(workspace, workspaceSize, xDev, yDev, zDev, totalLength,
                               &opInfo, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // ---- 5. Copy back and compare ----------------------------------------------
    CHECK_ACL(aclrtMemcpy(zOut.data(), totalLength * sizeof(float), zDev,
                          totalLength * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));

    int mismatches = 0;
    float maxAbsDiff = 0.0f;
    for (size_t i = 0; i < totalLength; ++i) {
        const float a = zOut[i];
        const float b = zRef[i];
        float diff = a - b;
        if (diff < 0.0f) {
            diff = -diff;
        }
        if (diff > maxAbsDiff) {
            maxAbsDiff = diff;
        }
        if (diff > 1e-2f) {
            ++mismatches;
        }
    }
    std::printf("[verify] max abs diff = %.6f, mismatches = %d / %zu\n", maxAbsDiff,
                mismatches, totalLength);

    // ---- 6. Cleanup --------------------------------------------------------------
    CHECK_ACL(aclrtFree(xDev));
    CHECK_ACL(aclrtFree(yDev));
    CHECK_ACL(aclrtFree(zDev));
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtFree(workspace));
    }
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    if (mismatches == 0) {
        std::printf("[verify] PASS\n");
        return 0;
    }
    std::printf("[verify] FAIL\n");
    return 1;
}
