#pragma once
#include <stdint.h>

constexpr int32_t SOFTMAX_UB_ELEMENTS = 16384;
constexpr int32_t SOFTMAX_COLUMN_TILE = 256;

struct SoftmaxTilingData {
    int64_t outer;
    int64_t axis;
    int64_t inner;
    int64_t isBfloat;
    int64_t columnTile;
};
