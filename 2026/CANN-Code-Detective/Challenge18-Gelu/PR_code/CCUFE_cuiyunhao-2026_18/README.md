# Challenge 18 · Gelu

长春财经学院（CCUFE） · [@cuiyunhao-2026](https://gitcode.com/cuiyunhao-2026)

[算子工程与运行方法](code/gelu/README.md) · [CANNJudge 提交 1978177](https://cannjudge.cn/cann_code_detective/challenge18-gelu/gelu/submission/6b21650f85ad43bbe0ae659e)

## 实现

- [Host 端](code/gelu/op_host/gelu_tiling.cpp)按输入类型选择模板。连续数据按 64 个元素对齐后分给至多 8 个核。对于题目中的 `(8, 2048)` 输入，每核处理 2048 个元素，分 4 次完成。
- [Kernel 端](code/gelu/op_kernel/gelu.h)使用双缓冲队列。整块用 `DataCopy`，不足 512 个元素的尾块用 `DataCopyPad` 按实际字节数搬运。
- FP16 输入提升到 FP32 再计算三次多项式和 tanh。Tanh 的输入、输出使用独立区域，四个常量按计算次序复用一块缓冲。最终结果按输入类型写回。

## 验证

CANNJudge 两个测试点均通过。另在 Ascend 910_93 上以 FP64 公式为参考值，验证了题设形状、非对齐尾块、分核边界和全部有限的 FP16 取值。为适配该设备，仅在本地测试副本中增加了对应的设备注册。

| 输入类型 | 通过用例 | 最大绝对误差 |
| --- | ---: | ---: |
| FP32 | 34/34 | 4.60 × 10⁻⁷ |
| FP16 | 35/35 | 9.74 × 10⁻⁴ |
