#include "add_custom.h"
namespace ascendc {
template<typename T>
__kernel__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR tiling) {
  add_custom_kernel(x, y, z, tiling);
}
}