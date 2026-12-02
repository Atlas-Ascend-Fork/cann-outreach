/*!
 * \file addcmul_tiling_data.h
 * \brief tiling data struct
 *
 * Addcmul 算子（第 14 期，系列首个三输入算子）的 tiling 数据。
 *
 * ★ 前三个字段名（totalNum / blockFactor / ubFactor）**不能改**：
 *   官方只读单测 tests/ut/op_kernel/test_addcmul.cpp 里直接按字段名赋值
 *       tilingData->totalNum    = size;
 *       tilingData->blockFactor = size;
 *       tilingData->ubFactor    = size;
 *   字段名一旦对不上，官方 kernel UT 直接编译不过。
 *
 * ★ value 是本题新增的属性字段（本期的第二个考点）：
 *   任务书要求「属性需在 op_def 中注册，由 Tiling 函数读取后写入 tilingData，
 *   再下发到 kernel 侧使用」，因此乘积缩放系数 value 必须随 tiling 数据下发：
 *       op_host/addcmul_def.cpp      this->Attr("value").Float()
 *       op_host/addcmul_tiling.cpp   GetAttrs()->GetAttrPointer<float>(0) → tiling->value
 *       op_kernel/addcmul.h          从 tilingData 读出 → 计算时使用
 *   默认值 1.0f 取自 torch.addcmul 的缺省 value。
 *
 * ★ 为什么末尾还有一个 uint32_t reserved：
 *   官方 host 单测 tests/ut/common/tiling_case_executor.cpp 把 tiling buffer
 *   **按 int64 数组序列化**后与期望字符串做 EXPECT_EQ 严格比较。
 *   若结构体是「3 个 int64 + 1 个 float」（sizeof 32），那 4 个字节的**结构体尾部填充**
 *   落在第 4 个 int64 的高 32 位里，而填充字节来自 GE 分配的 tiling buffer（未初始化）
 *   ⇒ 序列化结果**不确定**，任何硬编码的期望值都可能随机失配。
 *   显式补一个 uint32_t 字段把尾部填充占满（24 + 4 + 4 = 32，恰好 8 的整数倍，无尾部填充），
 *   并由 host 侧显式写 0 ⇒ 序列化结果确定，官方 host 单测的断言才有意义。
 */

#ifndef _ADDCMUL_TILING_DATA_H_
#define _ADDCMUL_TILING_DATA_H_

#include <cstdint> // int64_t / uint32_t：不依赖调用方的包含顺序

struct AddcmulTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 1;  // 每个核处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    float value = 1.0f;       // 乘积缩放系数（算子属性 value）
    uint32_t reserved = 0;    // 占满尾部填充，保证按 int64 序列化 tiling buffer 时结果确定
};
#endif
