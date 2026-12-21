#include "acl/acl.h"
#ifdef NATIVE_A2
#include "hello_world.cpp"
#else
#include "aclrtlaunch_hello_world.h"
#endif
#include <cstdio>
#include <fstream>
#include <vector>

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    fprintf(stderr, "%s failed: %d\n", #call, (int)rc); return 1; } } while (0)

int main() {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
#ifdef NATIVE_A2
    hello_world<<<8, nullptr, stream>>>();
#else
    CHECK(ACLRT_LAUNCH_KERNEL(hello_world)(8, stream));
#endif
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return 0;
}
