#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

struct AddCustomTilingData {
    uint32_t totalLength;   // 元素总数
    uint32_t tileNum;       // 每个核处理的块数
    uint32_t tileLength;    // 每块长度（对齐后）
    uint32_t tailLength;    // 尾块长度
};

#endif // ADD_CUSTOM_TILING_H
