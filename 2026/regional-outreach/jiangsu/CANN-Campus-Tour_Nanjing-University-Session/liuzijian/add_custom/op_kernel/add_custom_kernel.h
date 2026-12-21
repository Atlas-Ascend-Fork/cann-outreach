#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

namespace ascendc {
namespace add_custom {

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t HALF_TENSOR_SIZE = 64 * 1024;  // 64KB，按单核单次搬运量上限设置

class KernelAddCustom {
public:
    __aicore__ inline KernelAddCustom()
    {
        pipeInit();
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               uint64_t totalNum, uint64_t perCoreNum, uint32_t blockNum,
                               uint32_t coreIdx);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint64_t offset);
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut(uint64_t offset);

private:
    TPInit();
};

}  // namespace add_custom
}  // namespace ascendc

#endif  // ADD_CUSTOM_KERNEL_H