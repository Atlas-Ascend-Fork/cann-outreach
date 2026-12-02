# challenge11_sqrtcustom

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

小shape(16384)走8核x2048固定直线快路径(VECIN/VECOUT静态排布+8burst DataCopy+Sqrt单指令+出口MTE3_S同步)；大shape自动切8核满载+tile16384双缓冲多tile循环。
