#ifndef ATANH_TILING_H
#define ATANH_TILING_H

namespace optiling {

struct AtanhTilingData {
    uint32_t totalLength;  // 4 维 Shape 的总元素个数 N4*N3*N2*N1
    uint32_t tileLength;   // 每个核单次计算的元素个数
    uint32_t blockNum;     // 使用的核数
    uint32_t tailLength;   // 最后一个核处理的尾部元素个数
};

}  // namespace optiling

#endif  // ATANH_TILING_H
