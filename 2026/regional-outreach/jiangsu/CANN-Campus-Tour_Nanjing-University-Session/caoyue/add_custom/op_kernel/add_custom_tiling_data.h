/*!
 * \file add_custom_tiling_data.h
 * \brief add_custom 算子 tiling 数据结构（host 侧填充，kernel 侧读取）
 *
 * 逐元素加法只需传两个标量：
 *   - totalLength：总元素数（x/y/z 形状一致，各维相乘）
 *   - tileLength ：单核内每块元素数（host 指定的固定 tile 大小）
 * 多核切分（余数分摊）与核内分块、尾块处理均在 kernel 内完成，
 * 因此任意形状（含非对齐形状）都能被完整、正确地处理。
 */

#ifndef _ADD_CUSTOM_TILING_DATA_H_
#define _ADD_CUSTOM_TILING_DATA_H_

#include <cstdint>

struct AddCustomTilingData {
    uint32_t totalLength; // 总元素数（x/y/z 形状一致，逐维相乘）
    uint32_t tileLength;  // 单核内每块元素数（固定 tile 大小）
};

#endif // _ADD_CUSTOM_TILING_DATA_H_