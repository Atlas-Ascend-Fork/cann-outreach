# tanh

提交团队: 瑞众人寿保险有限责任公司
提交者: 吴先生


## 算子实现介绍

在 Ascend C 中直接调用：run_kernel 按 info_x 计算总元素数，fp32 走 tanh_kernel_f32，fp16 走 tanh_kernel_f16；启动 8 个核，每核用 DataCopyPad 搬到 UB 后按 4096 元素分块计算。按 tanh(x)=(e^2x−1)/(e^2x+1) 实现：先把 x 夹到 ±8.8，再依次执行 Mins/Maxs/Muls/Exp/Adds/Div；fp16 先 Cast 到 fp32计算再转回；队列 EnQue/DeQue 与 PipeBarrier&lt;PIPE_V&gt; 保证搬运与向量流水正确。
