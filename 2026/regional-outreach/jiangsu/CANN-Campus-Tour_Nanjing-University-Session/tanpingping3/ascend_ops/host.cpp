#include "nd_ops.h"
#include "aclrtlaunch_add_custom.h"
#include "aclrtlaunch_atanh_custom.h"
#include "aclrtlaunch_relu_custom.h"
#include "aclrtlaunch_gcd123.h"
#include "aclrtlaunch_inplace_rsqrt.h"
#include <algorithm>
#include <limits>

namespace ndops {
namespace {
template<class Shape>
bool numel(Shape shape, uint64_t& n)
{
    n = 0;
    for (auto d : shape.dim) if (d == 0) return true;
    n = 1;
    for (auto d : shape.dim) {
        if (n > std::numeric_limits<uint32_t>::max() / d) return false;
        n *= d;
    }
    return true;
}

uint32_t blocks(uint64_t n)
{
    return static_cast<uint32_t>(std::min<uint64_t>(8, (n + 1023) / 1024));
}
}

aclError AddCustom(void* x, Shape2 xs, void* y, Shape2 ys, void* z, aclrtStream stream)
{
    uint64_t n;
    if (xs.dim[0] != ys.dim[0] || xs.dim[1] != ys.dim[1] || !numel(xs, n))
        return ACL_ERROR_INVALID_PARAM;
    if (!n) return ACL_SUCCESS;
    if (!x || !y || !z) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(add_custom)(blocks(n), stream, x, y, z, n);
}

aclError GcdOutputShape(Shape4 a, Shape4 b, Shape4& out)
{
    Shape4 inferred{};
    for (int i = 0; i < 4; ++i) {
        auto x = a.dim[i], y = b.dim[i];
        if (x != y && x != 1 && y != 1) return ACL_ERROR_INVALID_PARAM;
        inferred.dim[i] = x == 1 ? y : x;
    }
    uint64_t n;
    if (!numel(inferred, n)) return ACL_ERROR_INVALID_PARAM;
    out = inferred;
    return ACL_SUCCESS;
}

aclError Gcd123(void* self, Shape4 a, void* other, Shape4 b, void* out, aclrtStream stream)
{
    Shape4 shape{};
    auto status = GcdOutputShape(a, b, shape);
    if (status != ACL_SUCCESS) return status;
    for (auto d : shape.dim) if (!d) return ACL_SUCCESS;
    if (!self || !other || !out) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(gcd123)(1, stream, self, other, out,
        a.dim[0], a.dim[1], a.dim[2], a.dim[3], b.dim[0], b.dim[1], b.dim[2], b.dim[3]);
}

aclError Relu(void* x, Shape4 shape, void* out, aclrtStream stream)
{
    uint64_t n;
    if (!numel(shape, n)) return ACL_ERROR_INVALID_PARAM;
    if (!n) return ACL_SUCCESS;
    if (!x || !out) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(relu_custom)(blocks(n), stream, x, out, n);
}

aclError Atanh(void* x, Shape4 shape, void* out, aclrtStream stream)
{
    uint64_t n;
    if (!numel(shape, n)) return ACL_ERROR_INVALID_PARAM;
    if (!n) return ACL_SUCCESS;
    if (!x || !out) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(atanh_custom)(blocks(n), stream, x, out, n);
}

aclError InplaceRsqrt(void* self, Shape4 shape, aclrtStream stream)
{
    uint64_t n;
    if (!numel(shape, n)) return ACL_ERROR_INVALID_PARAM;
    if (!n) return ACL_SUCCESS;
    if (!self) return ACL_ERROR_INVALID_PARAM;
    return ACLRT_LAUNCH_KERNEL(inplace_rsqrt)(blocks(n), stream, self, n);
}
}
