#include "acl/acl.h"
#ifdef NATIVE_A2
#include "add_relu.cpp"
#else
#include "aclrtlaunch_add_relu.h"
#endif
#include <cstdio>
#include <fstream>
#include <vector>

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    fprintf(stderr, "%s failed: %d\n", #call, (int)rc); return 1; } } while (0)

constexpr int bytes = 8 * 2048 * sizeof(float);
int upload(const char *file, void *&device) {
    std::vector<float> data(bytes / sizeof(float));
    std::ifstream f(file, std::ios::binary);
    if (!f.read((char*)data.data(), bytes)) return 1;
    CHECK(aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclrtMemcpy(device, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return 0;
}

int main() {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    void *x, *y, *b;
    CHECK(upload("x.bin", x));
    CHECK(upload("b.bin", b));
    CHECK(aclrtMalloc(&y, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
#ifdef NATIVE_A2
    add_relu<<<8, nullptr, stream>>>((uint8_t*)x, (uint8_t*)b, (uint8_t*)y);
#else
    CHECK(ACLRT_LAUNCH_KERNEL(add_relu)(8, stream, x, b, y));
#endif
    CHECK(aclrtSynchronizeStream(stream));
    std::vector<float> result(bytes / sizeof(float));
    CHECK(aclrtMemcpy(result.data(), bytes, y, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    std::ofstream file("output.bin", std::ios::binary);
    if (!file.write((char*)result.data(), bytes)) return 1;
    CHECK(aclrtFree(x));
    CHECK(aclrtFree(b));
    CHECK(aclrtFree(y));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return 0;
}
