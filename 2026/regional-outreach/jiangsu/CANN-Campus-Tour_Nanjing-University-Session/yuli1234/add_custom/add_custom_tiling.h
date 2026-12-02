#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

// host 与 device 共享的 tiling 参数
struct AddCustomTiling {
    uint32_t totalLength;
    uint32_t tileNum;
};

#endif  // ADD_CUSTOM_TILING_H
