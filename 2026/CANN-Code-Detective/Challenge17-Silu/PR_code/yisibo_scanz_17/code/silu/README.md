# silu

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

8核x2048固定直线快路径(16384专用)：单输入VECIN静态排布+8burst DataCopy，手写4-op(Muls(-1)→Exp→Adds(1)→Div)免高阶API开销，fp16走f32中间量Cast防e^-x溢出，出口MTE3_S同步；其余shape走STAGES=2双缓冲兜底，尾块DataCopyPad。
