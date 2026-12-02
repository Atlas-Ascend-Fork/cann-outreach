/*!
 * \file sqrt_tiling_data.h
 * \brief tiling data struct（紧凑 24B：totalLength + blockFactor + tileLength）
 *
 * kernel 端只需这三个标量即可完成任意大小（含隐藏大 shape）的切分：
 * - totalLength：总元素数（uint64，覆盖百万级以上 shape）
 * - blockFactor：每核元素负载，host 侧已对齐到 32B，保证整 tile 快路径
 * - tileLength ：核内单 tile 元素数（≤ MAX_TILE_LENGTH=8192 且 32B 对齐），
 *                由 host 按 shape 大小选择（小/大 shape 策略可独立调），kernel 运行时读取
 */

#ifndef _SQRT_TILING_DATA_H_
#define _SQRT_TILING_DATA_H_

#include <cstdint>

struct SqrtTilingData {
    // 默认清零：正常路径 host 会写全三字段，防御未初始化内存被内核读到垃圾值
    uint64_t totalLength = 0;   // 总元素数
    uint64_t blockFactor = 0;   // 每核元素负载（ceil(total/blocks) 后 32B 对齐）
    uint64_t tileLength = 0;    // 核内单 tile 元素数（双缓冲 stage 内 buffer 长度）
};
#endif // _SQRT_TILING_DATA_H_
