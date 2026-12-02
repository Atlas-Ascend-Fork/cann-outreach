/*!
 * \file exp_tiling_data.h
 * \brief Exp tiling data shared by host and kernel.
 */
#ifndef EXP_TILING_DATA_H
#define EXP_TILING_DATA_H
#include <cstdint>
struct ExpTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t ubFactor = 0;
};
#endif