#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

namespace add_custom {

// 每个数据块处理的元素个数, 必须是 VEC_CAL_LEN(32, float16) 的整数倍
constexpr int64_t BLOCK_DIM = 4096;

// host 与 kernel 共享的 tiling 结构, 必须 16 字节对齐
struct __attribute__((aligned(16))) AddCustomTiling {
    int64_t count;         // 总元素个数 x[0] * x[1]
    int64_t blockCount;    // 总块数 = ceil(count / BLOCK_DIM)
    int64_t lastBlockDim;  // 最后一块的元素个数
};

}  // namespace add_custom

#endif  // ADD_CUSTOM_TILING_H
