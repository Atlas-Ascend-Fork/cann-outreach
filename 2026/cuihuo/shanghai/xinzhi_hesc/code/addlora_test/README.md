# addlora_test

提交团队: 新致软件股份有限公司
提交者: hesc


## 算子实现介绍

使用动态分组微批处理，按 indices 建立 bucket 链表；两级矩阵乘累加保持 FP32，weightA/weightB 在 UB 内按行块复用，batch × H2 进行二维多核负载均衡。
