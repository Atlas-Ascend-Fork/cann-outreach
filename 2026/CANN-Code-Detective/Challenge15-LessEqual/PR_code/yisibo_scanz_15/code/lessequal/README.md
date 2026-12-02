# lessequal

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

8核x2048固定直线快路径(16384专用)：二输入VECIN静态排布+8burst DataCopy，Compare(CMPMODE::LE)生成掩码经Select与Cast得到bool(uint8)精确0/1，出口MTE3_S同步；其余shape走STAGES=2双缓冲循环兜底。
