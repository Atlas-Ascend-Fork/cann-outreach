/*
 * add_custom Kernel 实现
 * 使用 Ascend C 编程实现逐元素加法 z = x + y
 * 数据类型: float16, 数据格式: ND, Shape: 2D [N2, N1]
 */
#include "add_custom_kernel.h"
#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// 外部 Kernel 入口宏定义
extern "C" __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
    // 从 Tiling 数据中获取参数
    AddCustomTilingData *tiling = (AddCustomTilingData *)GetTilingData();
    uint64_t total_count = tiling->total_count;
    uint32_t core_num = tiling->core_num;

    // 实例化 Kernel 对象
    AddCustomKernel op;

    // 初始化: 设置输入输出地址和分块参数
    op.Init(x, y, z, total_count, core_num, 1);

    // 执行计算: z = x + y
    op.Process();
}