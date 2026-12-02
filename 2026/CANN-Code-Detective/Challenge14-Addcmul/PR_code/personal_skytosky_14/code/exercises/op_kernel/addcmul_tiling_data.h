/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

struct AddcmulTilingData {
    uint64_t totalLength;  // 总元素数量（uint64_t 承载，避免超大 shape 截断）
    uint32_t tileNum;      // 单核内分块数
    float value;           // 属性：乘积缩放系数（op_host 读取后经 tilingData 下发）
};
#endif
