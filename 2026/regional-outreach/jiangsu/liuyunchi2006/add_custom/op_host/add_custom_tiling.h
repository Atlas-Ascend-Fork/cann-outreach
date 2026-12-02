#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

// TilingData 结构：host 与 device 共享的切分参数
struct AddCustomTilingData {
    uint32_t totalLength; // 张量总元素数 N2 * N1
    uint32_t tileNum;     // 每个核循环次数（由 kernel 内计算，可保留用于校验）
};

#endif // ADD_CUSTOM_TILING_H
