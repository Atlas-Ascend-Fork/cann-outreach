#include "acl/acl.h"
#include "aclnn_leaky_relu_custom.h"
#include <cstdint>
#include <cstdio>

// PyTorch 持有设备内存和流，只释放本次调用创建的 ACL 资源。
struct Call {
    aclTensor *x = nullptr, *y = nullptr;
    void *workspace = nullptr;
    ~Call() {
        if (workspace) aclrtFree(workspace);
        if (y) aclDestroyTensor(y);
        if (x) aclDestroyTensor(x);
    }
};

static int report(int code, const char *stage) {
    const char *msg = aclGetRecentErrMsg();
    std::fprintf(stderr, "%s failed (%d): %s\n", stage, code, msg ? msg : "");
    return code;
}

extern "C" int run_leaky(void *src, void *dst, double a, aclrtStream stream) {
    const int64_t dims[] = {8, 200, 1024};
    const int64_t strides[] = {204800, 1024, 1};
    Call call;
    call.x = aclCreateTensor(dims, 3, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 3, src);
    call.y = aclCreateTensor(dims, 3, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 3, dst);
    if (!call.x || !call.y) return report(-1, "aclCreateTensor");
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    int rc = aclnnLeakyReluCustomGetWorkspaceSize(call.x, a, call.y, &bytes, &executor);
    if (rc) return report(rc, "GetWorkspaceSize");
    if (bytes) {
        rc = aclrtMalloc(&call.workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (rc) return report(rc, "aclrtMalloc");
    }
    rc = aclnnLeakyReluCustom(call.workspace, bytes, executor, stream);
    if (rc) return report(rc, "aclnnLeakyReluCustom");
    rc = aclrtSynchronizeStream(stream);
    return rc ? report(rc, "aclrtSynchronizeStream") : 0;
}
