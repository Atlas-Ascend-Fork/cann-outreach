/*!
 * \file leakyrelu_tiling_data.h
  * \brief tiling data struct
   */

   #ifndef _LEAKYRELU_TILING_DATA_H_
   #define _LEAKYRELU_TILING_DATA_H_

   struct LeakyreluTilingData {
       uint32_t totalLength;
           uint32_t tileNum;
               float negativeSlope;
               };
               #endif
               