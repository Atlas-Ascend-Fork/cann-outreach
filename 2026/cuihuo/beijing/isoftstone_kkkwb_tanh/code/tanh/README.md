# tanh

提交团队: 软通计算机有限公司
提交者: kkkwb


## 算子实现介绍

Ascend C Direct Invocation 直调；模板 TanhProcess&lt;T&gt; 统一处理 fp32/fp16：TPipe + 双缓冲
    TQue，按 2048 元素分 tile，DataCopy GM→UB，调用 AscendC::Tanh（fp16 内部转 fp32 计算，内部裁剪
    ±8.8），再 DataCopy UB→GM；run_kernel 从 TensorInfo 取 shape 乘积与 dtype，dtype=0 发
    tanh_kernel_fp32、dtype=1 发 tanh_kernel_fp16，以 &lt;&lt;&lt;1, nullptr, stream&gt;&gt;&gt; 启动
