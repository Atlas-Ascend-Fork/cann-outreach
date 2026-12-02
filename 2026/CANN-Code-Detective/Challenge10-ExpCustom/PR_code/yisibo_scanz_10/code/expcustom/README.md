# expcustom

提交团队: 易思博公司
提交者: scanz


## 算子实现介绍

8核x2048固定直线快路径(16384专用)：VECIN/VECOUT静态排布、输出偏移256B、单次DataCopy(8 burst)搬运、Exp单指令、出口MTE3_S同步；非16384 shape走通用双缓冲循环兜底。
