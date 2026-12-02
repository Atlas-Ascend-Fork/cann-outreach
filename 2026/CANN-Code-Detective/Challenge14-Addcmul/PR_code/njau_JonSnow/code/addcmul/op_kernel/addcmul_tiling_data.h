/*!
 * ile addcmul_tiling_data.h
  * rief tiling data struct
   */

   #ifndef _ADDCMUL_TILING_DATA_H_
   #define _ADDCMUL_TILING_DATA_H_

   struct AddcmulTilingData {
   uint32_t totalLength; // 总元素数量
   uint32_t tileNum;     // 单核内分块数
   float value;          // 乘积缩放系数（属性下发）
   };
   #endif
   