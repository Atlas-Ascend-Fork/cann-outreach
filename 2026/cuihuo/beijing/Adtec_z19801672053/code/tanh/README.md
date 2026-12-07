# tanh

提交团队: 先进数通
提交者: z19801672053


## 算子实现介绍

run_kernel 按 TensorGroupInfo 解析 16384 元素与 dtype，按 64            │  │ 实现方式 │ 元素对齐多核切分后 &lt;&lt;&lt;blocks, nullptr, stream&gt;&gt;&gt; 启动；kernel 用                  │
  │          │ TPipe/TQue/DataCopyPad 分 4096 元素 tile 搬运，fp32 用 Mins/Maxs 夹到 ±8.8 后     │  │          │ Muls→Exp→Adds→Div 计算 (e^2x-1)/(e^2x+1)；fp16 先 Cast 到 fp32 同式运算再转回
