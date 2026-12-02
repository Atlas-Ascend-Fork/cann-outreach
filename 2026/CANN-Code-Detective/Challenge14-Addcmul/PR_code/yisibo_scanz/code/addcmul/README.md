# addcmul

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

8核x2048固定直线快路径(16384专用)：三输入VECIN静态排布、8burst DataCopy、fp32 Mul原地+Axpy硬件单指令两指令完成、出口MTE3_S同步；其余shape走STAGES=2三输入双缓冲循环兜底。infershape校验三输入形状一致拒绝广播；UT补全tilingData清零与value字段。
