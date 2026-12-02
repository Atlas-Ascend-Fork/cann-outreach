/*!
 * \file clip_by_value_tiling_data.h
 * \brief ClipByValue tiling 数据结构（p00287621 实现）
 *
 * 采用「总长 / 单核块长 / 单次 UB 搬运长」三级切分字段：
 *   totalLength : 输入按 shape 各维相乘的总元素数
 *   blockLength : 单个 AI Vector 核负责的元素数（totalLength 均分向上取整）
 *   tileLength  : 核内每次搬进/搬出 UB 的元素数（受 UB 容量约束）
 */

#ifndef _CLIPBYVALUE_TILING_DATA_H_
#define _CLIPBYVALUE_TILING_DATA_H_

struct ClipByValueTilingData {
    int64_t totalLength = 0;  // 全部元素数量
    int64_t blockLength = 0;  // 单核负责的元素数量
    int64_t tileLength = 0;   // 单次 UB 搬运的元素数量
};
#endif
