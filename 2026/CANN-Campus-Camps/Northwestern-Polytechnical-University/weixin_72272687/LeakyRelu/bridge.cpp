#include "acl/acl.h"
#include "aclnn_leaky_relu_custom.h"

// 直接借用 torch_npu 的设备内存和当前流，不接管它们的生命周期。
extern "C" int run_leaky(void *x, void *a, void *y, aclrtStream stream) {
    int64_t dims[] = {8, 200, 1024}, strides[] = {204800, 1024, 1}, one[] = {1};
    auto make = [&](void *ptr) {
        return aclCreateTensor(dims, 3, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 3, ptr);
    };
    auto tx = make(x);
    auto ta = aclCreateTensor(one, 1, ACL_FLOAT, one, 0, ACL_FORMAT_ND, one, 1, a);
    auto ty = make(y);
    uint64_t size = 0;
    aclOpExecutor *executor = nullptr;
    void *work = nullptr;
    int rc = -1;
    if (tx && ta && ty)
        rc = aclnnLeakyReluCustomGetWorkspaceSize(tx, ta, ty, &size, &executor);
    if (!rc && size) rc = aclrtMalloc(&work, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (!rc) rc = aclnnLeakyReluCustom(work, size, executor, stream);
    if (!rc) rc = aclrtSynchronizeStream(stream);
    if (work) aclrtFree(work);
    if (tx) aclDestroyTensor(tx);
    if (ta) aclDestroyTensor(ta);
    if (ty) aclDestroyTensor(ty);
    return rc;
}
