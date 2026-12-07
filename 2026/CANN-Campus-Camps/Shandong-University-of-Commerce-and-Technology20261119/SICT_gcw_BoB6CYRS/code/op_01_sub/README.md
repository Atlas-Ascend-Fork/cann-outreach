# op_01_sub

提交团队: 山东商业职业技术大学
提交者: 高玉林


## 算子实现介绍

1. **单核实现：blockDim = 1**
2. **UB 切分 32B 对齐**
   - half：32B = 16 个元素，每次 tile 长度向上对齐 16
   - float：32B = 8 个元素，每次 tile 长度向上对齐 8
3. **Tiling 策略：totalLength 对齐到 BLOCK_SIZE 整数倍**
run_kernel 里先把总长度向上对齐到对齐粒度，满足题目 tiling 规则
4. 算子功能：`z = x - y`，函数名 sub_custom，支持 fp16/fp32 自动适配
直接覆盖提交。
