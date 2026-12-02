// ---------------------------------------------------------------------------
// add_custom.h
//
// Kernel entry declaration for the AddCustom operator.
// ---------------------------------------------------------------------------
#ifndef ADD_CUSTOM_KERNEL_H
#define ADD_CUSTOM_KERNEL_H

#include "kernel_operator.h"

/**
 * @brief Kernel entry for AddCustom: z = x + y (element-wise, fp16, ND).
 *
 * @param x  Input tensor x (fp16, 2-D [N2, N1], ND).
 * @param y  Input tensor y (fp16, 2-D [N2, N1], ND).
 * @param z  Output tensor z (fp16, 2-D [N2, N1], ND).
 */
extern "C" __aicore__ inline void AddCustom(__gm__ half *x, __gm__ half *y, __gm__ half *z);

#endif  // ADD_CUSTOM_KERNEL_H
