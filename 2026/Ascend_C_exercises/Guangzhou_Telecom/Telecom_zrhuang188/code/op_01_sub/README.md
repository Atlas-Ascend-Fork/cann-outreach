# op_01_sub

提交团队: 中国电信
提交者: 黄子荣


## 算子实现介绍

实现上先定义 SubCustomTilingData 承载 blockNum / totalLength / numPerCore / tailNumLastCore / dtype 等分核参数；核函数主体为模板类 KernelSub，内部用 TPipe 加 3 组 TQue 做双缓冲，按 CopyIn → Compute → CopyOut 三级流水驱动；对外暴露 extern "C" __global__ __vector__ void sub_custom(GM_ADDR, GM_ADDR, GM_ADDR, SubCustomTilingData) 入口，依据 tiling.dtype 实例化 KernelSub&lt;float&gt; 或 KernelSub&lt;half&gt;；Host 侧 run_kernel 从 info_x.tensors[0] 的 shape[] 求元素总数并读取 dtype，以 blockNum = min(availableCoreNum, ceil(total/TILE)) 分核、由尾核承担余数，经 %2 判定后发起 sub_custom&lt;&lt;&lt;blockNum, nullptr, stream&gt;&gt;&gt;(...)；精度方面 fp32 直接调用 AscendC::Sub，fp16 按最佳实践升精度处理，即 Cast(half→float) → Sub&lt;float&gt; → Cast(float→half, CAST_ROUND)；对齐上全程使用 DataCopyPad 配 DataCopyExtParams 保证非 32B 对齐安全（UB 端起始 32B 对齐由 TQue 保证），并用 count = min(TILE, 剩余) 处理尾部数据。
