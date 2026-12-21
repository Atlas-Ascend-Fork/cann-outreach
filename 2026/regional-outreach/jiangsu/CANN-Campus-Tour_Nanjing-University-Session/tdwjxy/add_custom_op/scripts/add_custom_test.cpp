#include "acl/acl.h"
#include "aclnn_add_custom.h"
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(rc)); throw std::runtime_error(#call); } } while (0)

struct Runtime {
    bool initialized = false, selected = false;
    aclrtStream stream = nullptr;
    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (selected) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};
struct Buffer {
    void *data = nullptr;
    aclTensor *tensor = nullptr;
    ~Buffer() {
        if (tensor) aclDestroyTensor(tensor);
        if (data) aclrtFree(data);
    }
    void init(int64_t rows, int64_t cols) {
        int64_t shape[] = {rows, cols}, strides[] = {cols, 1};
        CHECK(aclrtMalloc(&data, rows * cols * 2, ACL_MEM_MALLOC_NORMAL_ONLY));
        tensor = aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, shape, 2, data);
        if (!tensor) throw std::runtime_error("aclCreateTensor");
    }
};
void run(aclrtStream stream, int64_t m, int64_t n) {
    const size_t count = m * n, bytes = count * 2;
    // IEEE binary16 exact values: 1+2, -1+0.5, 0+1, 2+2.
    const uint16_t a[] = {0x3c00, 0xbc00, 0, 0x4000};
    const uint16_t b[] = {0x4000, 0x3800, 0x3c00, 0x4000};
    const uint16_t expected[] = {0x4200, 0xb800, 0x3c00, 0x4400};
    std::vector<uint16_t> x(count), y(count), z(count, 0xffff);
    auto index = [](size_t i) { return (i + i / 17 + i / 2048) % 4; };
    for (size_t i = 0; i < count; ++i) { x[i] = a[index(i)]; y[i] = b[index(i)]; }
    Buffer dx, dy, dz, ws;
    dx.init(m,n); dy.init(m,n); dz.init(m,n);
    CHECK(aclrtMemcpy(dx.data, bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dy.data, bytes, y.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dz.data, bytes, z.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    uint64_t size = 0;
    aclOpExecutor *exec = nullptr;
    CHECK(aclnnAddCustomGetWorkspaceSize(dx.tensor, dy.tensor, dz.tensor, &size, &exec));
    if (size) CHECK(aclrtMalloc(&ws.data, size, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK(aclnnAddCustom(ws.data, size, exec, stream));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(z.data(), bytes, dz.data, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < count; ++i) {
        if (z[i] != expected[index(i)]) {
            std::fprintf(stderr, "Mismatch at %zu: %04x vs %04x\n", i, unsigned(z[i]), unsigned(expected[index(i)]));
            throw std::runtime_error("incorrect output");
        }
    }
    std::printf("PASS %zu elements\n", count);
}
int main() {
    try {
        Runtime rt;
        CHECK(aclInit(nullptr)); rt.initialized = true;
        CHECK(aclrtSetDevice(0)); rt.selected = true;
        CHECK(aclrtCreateStream(&rt.stream));
        run(rt.stream,1,1); run(rt.stream,3,5); run(rt.stream,1,2049);
        run(rt.stream,8,2048); run(rt.stream,129,2049);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
    return 0;
}
