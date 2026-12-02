#include "acl/acl.h"
#include "op_api.h"

namespace AscendC {
extern "C" {
status_t AddCustomerHost(aclTensor* x1, aclTensor* x2, aclTensor* out, aclrtStream stream)
{
    auto shapeX1 = aclGetTensorDescShape(x1);
    auto shapeX2 = aclGetTensorDescShape(x2);
    auto shapeOut = aclGetTensorDescShape(out);
    uint64_t dataNum = 1;
    for (int i = 0; i < shapeX1.dimNum; i++) {
        dataNum *= shapeX1.dims[i];
    }
    AddCustomerKernel(x1, x2, out, dataNum, stream);
    return ACL_SUCCESS;
}
}
}