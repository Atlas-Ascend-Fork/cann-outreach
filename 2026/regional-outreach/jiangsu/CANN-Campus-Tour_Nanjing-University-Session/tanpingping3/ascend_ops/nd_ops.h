#pragma once
#include <cstdint>
#include "acl/acl.h"

namespace ndops {
// Device buffers hold contiguous ND binary16 data. Shape arguments are on host.
struct Shape2 { uint32_t dim[2]; };
struct Shape4 { uint32_t dim[4]; };
aclError AddCustom(void* x, Shape2 xs, void* y, Shape2 ys, void* z, aclrtStream stream);
aclError Atanh(void* x, Shape4 shape, void* out, aclrtStream stream);
aclError Relu(void* x, Shape4 shape, void* out, aclrtStream stream);
aclError InplaceRsqrt(void* self, Shape4 shape, aclrtStream stream);
aclError GcdOutputShape(Shape4 self, Shape4 other, Shape4& out);
aclError Gcd123(void* self, Shape4 a, void* other, Shape4 b, void* out, aclrtStream stream);
}
