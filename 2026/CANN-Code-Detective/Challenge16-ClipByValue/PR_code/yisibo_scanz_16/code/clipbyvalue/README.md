# clipbyvalue

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

8核x2048固定直线快路径(16384专用)：三输入VECIN静态排布+8burst DataCopy，Compare(CMPMODE::LE)+Min/Max两次裁剪精确输出bool(uint8)，出口MTE3_S同步；其余shape走STAGES=2三入一出双缓冲兜底，infershape校验三输入同形。
