/*!
 * \file add_custom_tiling_data.h
 * \brief add_custom 算子 tiling 数据结构
 */

#ifndef _ADD_CUSTOM_TILING_DATA_H_
#define _ADD_CUSTOM_TILING_DATA_H_

struct AddCustomTilingData {
    uint32_t totalLength; // 总元素数量
    uint32_t tileNum;     // 单核内分块数
};
#endif
