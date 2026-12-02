#ifndef RELU_TILING_H
#define RELU_TILING_H

struct ReluTilingData {
    uint32_t dim0 = 0;  // N4
    uint32_t dim1 = 0;  // N3
    uint32_t dim2 = 0;  // N2
    uint32_t dim3 = 0;  // N1
    uint32_t dataTotal = 0;      // 元素总数
    uint32_t blockLength = 0;    // 每个核处理的元素数
    uint32_t formerNum = 0;      // 大块核数
    uint32_t tailNum = 0;        // 小块核数
    uint32_t formerLength = 0;   // 大块长度
    uint32_t tailLength = 0;     // 小块长度
};

#endif  // RELU_TILING_H
