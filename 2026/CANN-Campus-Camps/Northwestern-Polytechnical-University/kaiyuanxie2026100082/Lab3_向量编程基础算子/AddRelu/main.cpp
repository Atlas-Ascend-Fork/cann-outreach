#include <cmath>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" __global__ __aicore__ void addrelu_custom(GM_ADDR, GM_ADDR, GM_ADDR);
#else
#include "acl/acl.h"
extern void addrelu_custom_do(uint32_t, void *, uint8_t *, uint8_t *, uint8_t *);
#endif

namespace {
constexpr uint32_t blockDim = 8;
constexpr size_t count = blockDim * 2048;
constexpr size_t bytes = count * sizeof(float);
using Tensor = std::vector<float>;

Tensor Read(const char *path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(bytes)) {
        throw std::runtime_error(std::string("Expected 65536 bytes of float32 in ") + path);
    }
    Tensor data(count);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(data.data()), bytes)) {
        throw std::runtime_error(std::string("Read failed: ") + path);
    }
    return data;
}

#ifdef ASCENDC_CPU_DEBUG
void Run(const Tensor &x, const Tensor &y, Tensor &z)
{
    auto a = static_cast<uint8_t *>(AscendC::GmAlloc(bytes));
    auto b = static_cast<uint8_t *>(AscendC::GmAlloc(bytes));
    auto c = static_cast<uint8_t *>(AscendC::GmAlloc(bytes));
    if (a && b && c) {
        std::memcpy(a, x.data(), bytes);
        std::memcpy(b, y.data(), bytes);
        AscendC::SetKernelMode(AscendC::KernelMode::AIV_MODE);
        ICPU_RUN_KF(addrelu_custom, blockDim, a, b, c);
        std::memcpy(z.data(), c, bytes);
    }
    const bool ok = a && b && c;
    if (a) AscendC::GmFree(a);
    if (b) AscendC::GmFree(b);
    if (c) AscendC::GmFree(c);
    if (!ok) throw std::runtime_error("GmAlloc failed");
}
#else
void Check(aclError ret, const char *name)
{
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(std::string(name) + " failed: " + std::to_string(ret));
    }
}

// 设备编号使用容器中的逻辑编号。异常退出时也按逆序释放资源。
struct Session {
    bool initialized = false, selected = false;
    aclrtStream stream = nullptr;
    void *a = nullptr, *b = nullptr, *c = nullptr;
    ~Session()
    {
        if (c) aclrtFree(c);
        if (b) aclrtFree(b);
        if (a) aclrtFree(a);
        if (stream) aclrtDestroyStream(stream);
        if (selected) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
};

void Run(const Tensor &x, const Tensor &y, Tensor &z)
{
    Session s;
    Check(aclInit(nullptr), "aclInit");
    s.initialized = true;
    Check(aclrtSetDevice(0), "aclrtSetDevice");
    s.selected = true;
    Check(aclrtCreateStream(&s.stream), "aclrtCreateStream");
    for (auto p : {&s.a, &s.b, &s.c}) {
        Check(aclrtMalloc(p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }
    Check(aclrtMemcpy(s.a, bytes, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy x");
    Check(aclrtMemcpy(s.b, bytes, y.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy y");
    Check(aclrtMemset(s.c, bytes, 0xff, bytes), "fill output with NaN");
    addrelu_custom_do(blockDim, s.stream, static_cast<uint8_t *>(s.a),
                      static_cast<uint8_t *>(s.b), static_cast<uint8_t *>(s.c));
    Check(aclrtSynchronizeStream(s.stream), "aclrtSynchronizeStream");
    Check(aclrtMemcpy(z.data(), bytes, s.c, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy z");
}
#endif
} // namespace

int main()
{
    try {
        const auto x = Read("input/input_x.bin");
        const auto y = Read("input/input_y.bin");
        const auto golden = Read("output/golden.bin");
        Tensor z(count);
        Run(x, y, z);
        std::ofstream out("output/output_z.bin", std::ios::binary);
        out.write(reinterpret_cast<const char *>(z.data()), bytes);
        out.close();
        if (!out) throw std::runtime_error("Cannot write output/output_z.bin");

        size_t errors = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(z[i]) || !std::isfinite(golden[i]) ||
                std::abs(z[i] - golden[i]) > 1e-6f + 1e-5f * std::abs(golden[i])) {
                if (++errors <= 5) {
                    std::cerr << "i=" << i << " got=" << z[i] << " expected=" << golden[i] << '\n';
                }
            }
        }
        if (errors) {
            std::cerr << "[FAIL] mismatches: " << errors << '/' << count << '\n';
            return 1;
        }
        std::cout << "[PASS] AddRelu " << count << '/' << count << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
