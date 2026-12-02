#include "data_utils.h"
#include "kernel_operator.h"
#include "add_custom_tiling.h"

extern "C" void add_custom_do(uint32_t blockDim, void *l2ctrl, void *stream,
                              uint8_t *x, uint8_t *y, uint8_t *z, uint8_t *tiling);

int32_t main(int32_t argc, char *argv[])
{
    const uint32_t N2 = 4, N1 = 4096;              // 2 维形状 [N2, N1]
    const uint32_t blockDim = 1;                    // 使用的核数
    const uint32_t totalLength = N2 * N1;
    size_t fileSize = totalLength * sizeof(uint16_t);

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(fileSize);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(fileSize);
    uint8_t *z = (uint8_t *)AscendC::GmAlloc(fileSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(sizeof(AddCustomTilingData));

    ReadFile("./input/input_x.bin", fileSize, x, fileSize);
    ReadFile("./input/input_y.bin", fileSize, y, fileSize);

    AddCustomTilingData *tilingData = reinterpret_cast<AddCustomTilingData *>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileNum = totalLength / 4096;

    add_custom_do(blockDim, nullptr, nullptr, x, y, z, tiling);

    // CPU 调试模式下将结果写入文件供比对
    WriteFile("./output/output_z.bin", z, fileSize);

    AscendC::GmFree((void *)x);
    AscendC::GmFree((void *)y);
    AscendC::GmFree((void *)z);
    AscendC::GmFree((void *)tiling);
    return 0;
}
