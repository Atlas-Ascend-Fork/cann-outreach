// Run on the target device. All constants are IEEE 754 binary16 bit patterns.
#include "nd_ops.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace ndops;

static void check(aclError status, const char* where)
{
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed (%d)\n", where, static_cast<int>(status));
        std::exit(1);
    }
}
#define ACL(call) check((call), #call)

static void upload(void* device, const std::vector<uint16_t>& values)
{
    size_t size = values.size() * sizeof(uint16_t);
    ACL(aclrtMemcpy(device, size, values.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
}

static void expect(const char* op, aclrtStream stream, void* device,
                   const std::vector<uint16_t>& expected, int tolerance = 0)
{
    ACL(aclrtSynchronizeStream(stream));
    std::vector<uint16_t> result(expected.size());
    size_t bytes = result.size() * sizeof(uint16_t);
    ACL(aclrtMemcpy(result.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < result.size(); ++i) {
        const unsigned bits = result[i] & 0x7fff;
        bool ok = result[i] == expected[i];
        if ((expected[i] & 0x7fff) > 0x7c00) ok = bits > 0x7c00;
        else if ((expected[i] & 0x7fff) < 0x7c00 && bits < 0x7c00)
            ok = std::abs(int(result[i]) - int(expected[i])) <= tolerance;
        if (!ok) {
            std::fprintf(stderr, "%s[%zu] got 0x%04x, expected 0x%04x\n",
                         op, i, unsigned(result[i]), unsigned(expected[i]));
            std::exit(2);
        }
    }
}

int main()
{
    ACL(aclInit(nullptr));
    ACL(aclrtSetDevice(0));
    aclrtStream stream;
    ACL(aclrtCreateStream(&stream));
    constexpr uint32_t n = 8193;
    void *a, *b, *out;
    for (void** ptr : {&a, &b, &out})
        ACL(aclrtMalloc(ptr, n * 2, ACL_MEM_MALLOC_HUGE_FIRST));

    upload(a, std::vector<uint16_t>(n, 0xbc00)); // -1
    upload(b, std::vector<uint16_t>(n, 0x4200)); // 3
    ACL(AddCustom(a, {{1,n}}, b, {{1,n}}, out, stream));
    expect("add_custom", stream, out, std::vector<uint16_t>(n, 0x4000));

    upload(a, {0xc000, 0, 0x4200});
    ACL(Relu(a, {{1,1,1,3}}, out, stream));
    expect("relu", stream, out, {0,0,0x4200});
    upload(a, {0xb800, 0, 0x3800, 0xbc00, 0x3c00, 0x4000});
    ACL(Atanh(a, {{1,1,2,3}}, out, stream));
    expect("atanh", stream, out, {0xb865,0,0x3865,0xfc00,0x7c00,0x7e00}, 1);

    Shape4 sa{{2,1,1,2}}, sb{{1,3,1,1}}, so{};
    ACL(GcdOutputShape(sa, sb, so));
    if (so.dim[0]!=2 || so.dim[1]!=3 || so.dim[2]!=1 || so.dim[3]!=2) return 2;
    upload(a, {0xca00,0,0x4300,0x4800}); // -12, 0, 3.5, 8
    upload(b, {0x4600,0x4400,0});       // 6, 4, 0
    ACL(Gcd123(a, sa, b, sb, out, stream));
    expect("gcd123", stream, out, {0x4600,0x4600,0x4400,0x4400,0x4a00,0,
                                    0x7e00,0x4000,0x7e00,0x4400,0x7e00,0x4800});

    upload(a, std::vector<uint16_t>(n, 0x4400)); // 4 -> 0.5, same address
    ACL(InplaceRsqrt(a, {{1,1,1,n}}, stream));
    expect("inplace_rsqrt", stream, a, std::vector<uint16_t>(n, 0x3800), 4);
    for (void* ptr : {out,b,a}) ACL(aclrtFree(ptr));
    ACL(aclrtDestroyStream(stream));
    ACL(aclrtResetDevice(0));
    ACL(aclFinalize());
    std::puts("PASS: five ND float16 kernels");
}
