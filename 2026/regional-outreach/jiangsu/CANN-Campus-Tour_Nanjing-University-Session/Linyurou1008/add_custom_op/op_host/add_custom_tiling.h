/**
 * add_custom operator tiling parameters
 * Defines tile sizes and buffer configuration for the operator
 */

#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H

#include <stdint.h>

/**
 * Tiling parameter structure for add_custom operator
 * 2D input: [N2, N1], data type: float16
 */
struct AddCustomTiling {
    uint32_t totalElement;  // Total number of elements (N2 * N1)
    uint32_t calcLen;       // Elements per tile (tile size)
    uint32_t n1;           // Inner dimension size (N1)
    uint32_t n2;           // Outer dimension size (N2)
};

/**
 * Default tile configuration
 * Based on Ascend 910 AI processor specifications:
 * - UB (Unified Buffer) size: 1.8MB
 * - Each element: 2 bytes (float16)
 * - Buffer overhead: ~20%
 * - Recommended tile size: 65536 elements (128KB per buffer)
 */
constexpr uint32_t DEFAULT_TILE_SIZE = 65536;

/**
 * Calculate optimal tile size based on total elements
 * Ensures tile size doesn't exceed total elements
 */
inline uint32_t CalculateTileSize(uint32_t totalElement) {
    if (totalElement <= DEFAULT_TILE_SIZE) {
        return totalElement;
    }
    return DEFAULT_TILE_SIZE;
}

/**
 * Calculate total tiles needed
 */
inline uint32_t CalculateTileCount(uint32_t totalElement, uint32_t tileSize) {
    return (totalElement + tileSize - 1) / tileSize;
}

#endif // ADD_CUSTOM_TILING_H