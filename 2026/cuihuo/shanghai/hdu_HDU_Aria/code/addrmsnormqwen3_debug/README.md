# addrmsnormqwen3_debug

提交团队: 杭州电子科技大学
提交者: kkio-


## 算子实现介绍

AddRmsNormQwen3 AscendC 直调实现：host 侧按总元素量做 work-block 切分（ELEMS_PER_BLOCK=6144）抑制 per-block 固定税；device 侧用 TQue 双缓冲 + 单 tile 扁平流水，逐行 DataCopyPad 处理非 32B 对齐末维，FP32 域完成残差加与平方和归约，rstd 用 sqrtf 等价标量路径（bit 种子 + 两次 Newton）规避 device 禁用 sqrtf，gamma 在 FP32 域乘后再 Cast 回 bf16。
