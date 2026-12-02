#pragma once

#include "kernel_operator.h"
#include "tiling_config.h"

namespace tiles {
__aicore__ inline uint32_t SizeAt(uint64_t offset, uint64_t total)
{
    const uint64_t remaining = total - offset;
    return remaining < kElements ? static_cast<uint32_t>(remaining) : kElements;
}

template <AscendC::HardEvent event>
__aicore__ inline void Wait(AscendC::TPipe& pipe)
{
    const int32_t id = static_cast<int32_t>(pipe.FetchEventID(event));
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Read(const AscendC::LocalTensor<T>& dst,
                            const AscendC::GlobalTensor<T>& src, uint32_t count)
{
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    const AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, {}};
    AscendC::DataCopyPad(dst, src, copy, pad);
}

template <typename T>
__aicore__ inline void Write(const AscendC::GlobalTensor<T>& dst,
                             const AscendC::LocalTensor<T>& src, uint32_t count)
{
    const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(dst, src, copy);
}
} // namespace tiles
