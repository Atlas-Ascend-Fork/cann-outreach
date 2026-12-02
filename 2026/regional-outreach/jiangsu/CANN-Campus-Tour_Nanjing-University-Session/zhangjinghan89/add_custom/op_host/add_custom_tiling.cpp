/**
 * @file add_custom_tiling.cpp
 * @brief add_custom 算子 Tiling 数据划分计算实现（Host 侧）
 *
 * 将 N2 * N1 个元素尽量均分给 blockNum 个 AI Core，
 * 不能整除的余数由前 perBlockRemainder 个 AI Core 各多承担 1 个元素。
 */
#include "add_custom_tiling.h"

void SetAddCustomTiling(AddCustomTilingData &tiling, uint32_t totalLength, uint32_t blockNum)
{
    tiling.totalLength = totalLength;
    tiling.blockNum = blockNum;
    if (blockNum == 0) {
        tiling.perBlock = totalLength;
        tiling.perBlockRemainder = 0;
        return;
    }
    tiling.perBlock = totalLength / blockNum;
    tiling.perBlockRemainder = totalLength % blockNum;
}
