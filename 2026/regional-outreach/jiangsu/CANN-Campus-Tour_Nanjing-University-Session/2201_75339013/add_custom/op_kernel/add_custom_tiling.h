#ifndef TRAINING_ADD_CUSTOM_TILING_H
#define TRAINING_ADD_CUSTOM_TILING_H

#include <cstdint>

// A 32-byte data block holds 16 half elements.
constexpr uint32_t ADD_CUSTOM_GROUP_SIZE = 16;

struct AddCustomTilingData {
    uint32_t totalElements;
    uint32_t blockCount;
};

#endif
