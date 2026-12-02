/*
 * atanh 算子 - 构建配置头文件
 * 集中定义 host/device 两侧共享的构建期常量，便于统一维护。
 */
#ifndef ATANH_BUILD_H
#define ATANH_BUILD_H

// 算子名称与版本
#define ATANH_OP_NAME "atanh"
#define ATANH_OP_VERSION "1.0.0"

// 数据类型与格式约束
#define ATANH_DATA_TYPE_FP16  0x0F  // DataType::DT_FLOAT16
#define ATANH_FORMAT_ND       0x00  // TensorFormat::ND
#define ATANH_DIM_NUM         4     // 4 维输入 [N4, N3, N2, N1]

// 双缓存数量（TQue 深度）
#define ATANH_BUFFER_NUM      2

// tiling 参数
#define ATANH_TILE_ALIGN_ELEMS   32    // 单次搬运元素对齐（float16 下 32B）
#define ATANH_TILE_MAX_ELEMS     131072 // 单次处理最大元素数（128K）

// 当前启用多核数（1 表示单核，扩展多核时修改此处与 TilingFunc）
#define ATANH_BLOCK_DIM       1

#endif // ATANH_BUILD_H
